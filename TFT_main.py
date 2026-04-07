# -*- coding: utf-8 -*-
"""TFTAgent demo main loop."""

import asyncio
import json
import os
import random
from collections import Counter
from datetime import datetime
from typing import Dict, List, Optional

from agentscope.agent import ReActAgent
from agentscope.formatter import DashScopeMultiAgentFormatter
from agentscope.message import Msg
from agentscope.model import OpenAIChatModel

from TFT_config import DECISION_SCORING_CONFIG, ROLES_SETUP, TRAIT_BREAKPOINTS
from TFT_prompts import get_simple_trait_prompt, get_system_prompt
from TFT_schemas import ActionModel, ReflectionModel, SimpleTraitModel
from TFT_state import GameEngine
from tft_rag import TFTChampionRAG, TFTItemRAG

NAMES = ["迅哥", "红莲", "flancy", "梨落", "李图川"]
TOTAL_STAGES = 7
ROUNDS_PER_STAGE = 6


class TFTGame:
    def __init__(self):
        random.shuffle(ROLES_SETUP)
        self.engine = GameEngine(NAMES, ROLES_SETUP)
        self.agents: Dict[str, ReActAgent] = {}
        self.belief_states = {name: "开局，暂无情报。" for name in NAMES}
        self.round_log_path = os.getenv("TFT_ROUND_LOG_PATH", os.path.join(os.path.dirname(__file__), "sgs_round_log.txt"))
        self.zh_name_map = self._load_chinese_name_map()

        self.model = OpenAIChatModel(
            model_name=os.getenv("LLM_MODEL_ID", "qwen-max"),
            api_key=os.getenv("LLM_API_KEY", "sk-xxxxxx"),
            client_args={
                "base_url": os.getenv("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
            },
        )

        self.champ_rag = TFTChampionRAG(champions_json_path=os.getenv("TFT_CHAMPIONS_PATH"))
        self.item_rag = TFTItemRAG(items_json_path=os.getenv("TFT_ITEMS_PATH"))
        self.champ_rag_enabled = self.champ_rag.load()
        self.item_rag_enabled = self.item_rag.load()
        self.item_meta_map = self._build_item_meta_map()
        self.base_components = self.item_rag.get_base_components() if self.item_rag_enabled else []

        if self.item_rag_enabled and self.base_components:
            for p in self.engine.players.values():
                p.components.extend(random.sample(self.base_components, k=min(2, len(self.base_components))))

    @staticmethod
    def _normalize_name_key(name: str) -> str:
        key = "".join(ch for ch in (name or "").lower() if ch.isalnum())
        if key.startswith("the"):
            key = key[3:]
        return key

    def _load_chinese_name_map(self) -> Dict[str, str]:
        """Build EN-style key -> Chinese name mapping from champions.json."""
        mapping: Dict[str, str] = {}
        candidates = [
            os.getenv("TFT_CHAMPIONS_PATH"),
            os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "simulator", "data", "generated", "champions.json")),
        ]

        for path in candidates:
            if not path or not os.path.exists(path):
                continue
            try:
                with open(path, "r", encoding="utf-8") as f:
                    champions = json.load(f)
            except Exception:
                continue

            for c in champions:
                zh = c.get("name", "")
                if not zh:
                    continue

                id_slug = (c.get("id", "") or "").lower()
                if id_slug.startswith("tft") and "-" in id_slug:
                    id_slug = "-".join(id_slug.split("-")[1:])
                api_name = (c.get("apiName", "") or "")
                api_name = api_name.split("_", 1)[-1] if "_" in api_name else api_name

                keys = {
                    self._normalize_name_key(id_slug),
                    self._normalize_name_key(api_name),
                    self._normalize_name_key(c.get("shortName", "")),
                    self._normalize_name_key(c.get("name", "")),
                }
                for k in keys:
                    if k:
                        mapping[k] = zh
            if mapping:
                break

        return mapping

    def _display_unit_name(self, raw_name: str) -> str:
        zh = self.zh_name_map.get(self._normalize_name_key(raw_name), "")
        if not zh:
            return raw_name
        return zh

    def _display_unit_with_star(self, unit: Dict) -> str:
        return f"{self._display_unit_name(unit.get('name', ''))}({int(unit.get('star', 1))}星)"

    def _build_item_meta_map(self) -> Dict[str, Dict]:
        if not self.item_rag_enabled:
            return {}
        mapping: Dict[str, Dict] = {}
        for rec in getattr(self.item_rag, "_records", []):
            for key in [rec.get("name", ""), rec.get("raw_name", ""), rec.get("api_name", "")]:
                nk = self._normalize_name_key(key)
                if nk:
                    mapping[nk] = rec
        return mapping

    def _item_preference_tags(self, item_name: str) -> set:
        rec = self.item_meta_map.get(self._normalize_name_key(item_name), {})
        text_parts = [
            item_name,
            rec.get("name", ""),
            rec.get("raw_name", ""),
            " ".join(rec.get("tags", [])),
            " ".join((rec.get("effects") or {}).keys()),
            rec.get("desc_raw", ""),
        ]
        text = " ".join(text_parts).lower()
        tags = set()
        if any(k in text for k in ["spell", "mana", "abilitypower", "ap", "法强", "法力", "蓝"]):
            tags.add("magic")
        if any(k in text for k in ["attackdamage", "ad", "attackspeed", "crit", "physical", "攻速", "暴击", "攻击"]):
            tags.add("attack")
        if any(k in text for k in ["armor", "magicresist", "health", "durability", "shield", "护甲", "魔抗", "生命", "护盾"]):
            tags.add("tank")
        if not tags:
            tags.add("universal")
        return tags

    @staticmethod
    def _unit_archetype_tags(unit: Dict) -> set:
        role_text = (unit.get("role", "") or "").lower()
        tags = set()
        if any(k in role_text for k in ["magic", "caster"]):
            tags.add("magic")
        if any(k in role_text for k in ["attack", "marksman", "assassin", "sniper"]):
            tags.add("attack")
        if any(k in role_text for k in ["tank", "vanguard", "bastion", "warden"]):
            tags.add("tank")
        if any(k in role_text for k in ["fighter", "bruiser", "brawler"]):
            tags.add("attack")
            tags.add("tank")
        if not tags:
            tags.add("universal")
        return tags

    def _score_item_target(self, unit: Dict, item_tags: set, on_board: bool) -> float:
        unit_tags = self._unit_archetype_tags(unit)
        match = len(item_tags.intersection(unit_tags))
        equipped_cnt = len(unit.get("equipped_items", []))
        if equipped_cnt >= 3:
            return -9999.0
        score = 0.0
        score += 10.0 * match
        if "universal" in item_tags:
            score += 4.0
        if on_board:
            score += 5.0
        score += float(int(unit.get("star", 1))) * 2.0
        score += float(int(unit.get("cost", 1))) * 0.8
        score -= float(equipped_cnt) * 1.2
        return score

    def _auto_assign_items_for_player(self, player_name: str) -> List[Dict]:
        p = self.engine.players[player_name]
        if not p.items:
            return []

        board_uuids = {u.get("uuid", "") for u in p.board}
        units = p.board + [u for u in p.bench if u.get("uuid", "") not in board_uuids]
        if not units:
            return []

        assigned = []
        remain = []

        for item_name in p.items:
            tags = self._item_preference_tags(item_name)
            best_unit = None
            best_score = -99999.0
            for unit in units:
                s = self._score_item_target(unit, tags, unit.get("uuid", "") in board_uuids)
                if s > best_score:
                    best_score = s
                    best_unit = unit

            if not best_unit or best_score < -1000:
                remain.append(item_name)
                continue

            best_unit.setdefault("equipped_items", []).append(item_name)
            assigned.append(
                {
                    "item_name": item_name,
                    "item_tags": sorted(tags),
                    "unit_name": self._display_unit_name(best_unit.get("name", "")),
                    "unit_uuid": best_unit.get("uuid", ""),
                    "unit_star": int(best_unit.get("star", 1)),
                    "slot": len(best_unit.get("equipped_items", [])),
                }
            )

        p.items = remain
        return assigned

    @staticmethod
    def _display_streak_plan(plan: str) -> str:
        mapping = {
            "win_streak": "冲连胜",
            "lose_streak": "养连败",
            "auto": "看牌随机应变",
        }
        return mapping.get(plan, "看牌随机应变")

    def _get_trait_activation_summary(self, units: List[Dict]) -> List[Dict]:
        trait_counts = self._get_trait_counts(units)
        summary = []
        for trait, count in sorted(trait_counts.items(), key=lambda x: (-x[1], x[0])):
            breakpoints = TRAIT_BREAKPOINTS.get(trait, [2])
            active_tier = 0
            next_tier = 0
            for bp in breakpoints:
                if count >= bp:
                    active_tier = bp
                elif next_tier == 0:
                    next_tier = bp
            if active_tier <= 0:
                continue
            summary.append(
                {
                    "trait": trait,
                    "count": count,
                    "active_tier": active_tier,
                    "next_tier": next_tier,
                }
            )
        return summary

    def _grant_components_for_round(self, player_name: str, count: int = 1) -> List[str]:
        if not self.base_components or count <= 0:
            return []
        p = self.engine.players[player_name]
        granted = []
        for _ in range(count):
            c = random.choice(self.base_components)
            p.components.append(c)
            granted.append(c)
        return granted

    def _grant_random_unit_to_player(self, player_name: str, max_cost: Optional[int] = None) -> Optional[Dict]:
        p = self.engine.players[player_name]
        if max_cost is None:
            pool = self.engine.unit_pool[:]
        else:
            pool = [u for u in self.engine.unit_pool if int(u.get("cost", 1)) <= max_cost]
            if not pool:
                pool = self.engine.unit_pool[:]

        if not pool:
            return None

        chosen = dict(random.choice(pool))
        p.bench.append(chosen)
        self.engine.trigger_star_upgrades(player_name)
        return chosen

    def _apply_stage_round_rewards(self, player_name: str, stage_num: int, round_in_stage: int) -> Dict:
        reward = {
            "reward_type": "none",
            "components_gained": [],
            "units_gained": [],
        }

        # Stage round 4: one component + one random unit with cost <= stage+1.
        if round_in_stage == 4:
            reward["reward_type"] = "stage_round_4"
            reward["components_gained"] = self._grant_components_for_round(player_name, count=1)
            unit = self._grant_random_unit_to_player(player_name, max_cost=stage_num + 1)
            if unit:
                reward["units_gained"].append(unit)

        # Stage round 6 (jungle): one random unit + up to 3 components.
        elif round_in_stage == 6:
            reward["reward_type"] = "jungle"
            comp_count = random.randint(1, 3)
            reward["components_gained"] = self._grant_components_for_round(player_name, count=comp_count)
            unit = self._grant_random_unit_to_player(player_name)
            if unit:
                reward["units_gained"].append(unit)

        return reward

    def _grant_stage1_value_package(
        self,
        player_name: str,
        total_value: int = 10,
        max_unit_value: int = 5,
        max_unit_cost: int = 3,
    ) -> Dict:
        """Give fixed stage-1 package value split across gold and random units."""
        p = self.engine.players[player_name]
        value_left = max(0, int(total_value))
        units_gained: List[Dict] = []

        # Stage 1 constraint: unit value <= 5 and only cost <= 3 units can drop.
        unit_value_budget = random.randint(0, min(value_left, int(max_unit_value)))
        attempts = 0
        while unit_value_budget > 0 and attempts < 24:
            attempts += 1
            affordable = [
                u
                for u in self.engine.unit_pool
                if int(u.get("cost", 1)) <= unit_value_budget and int(u.get("cost", 1)) <= int(max_unit_cost)
            ]
            if not affordable:
                break
            chosen = dict(random.choice(affordable))
            p.bench.append(chosen)
            units_gained.append(chosen)
            cost = int(chosen.get("cost", 1))
            unit_value_budget -= cost
            value_left -= cost

        # Remaining value is granted as gold.
        p.gold += value_left
        self.engine.trigger_star_upgrades(player_name)
        return {
            "gold_gained": value_left,
            "units_gained": units_gained,
            "unit_value_gained": max(0, int(total_value) - value_left),
            "unit_value_cap": int(max_unit_value),
            "unit_cost_cap": int(max_unit_cost),
            "total_value": int(total_value),
        }

    def _prioritize_two_star_buys(self, player_name: str, planned_buy_uuids: List[str], max_buys: int = 5) -> List[str]:
        """Bias buy decisions toward units that can more easily become 2-star."""
        p = self.engine.players[player_name]
        shop_by_uuid = {u.get("uuid", ""): u for u in p.shop if u.get("uuid")}
        budget = p.gold

        name_counts: Dict[str, int] = {}
        for u in p.bench + p.board:
            if int(u.get("star", 1)) != 1:
                continue
            nm = u.get("name", "")
            name_counts[nm] = name_counts.get(nm, 0) + 1

        selected: List[str] = []

        # First, buy units already close to upgrade path (已有1星同名).
        candidates = []
        for u in p.shop:
            uid = u.get("uuid", "")
            nm = u.get("name", "")
            if not uid:
                continue
            owned = name_counts.get(nm, 0)
            if owned <= 0:
                continue
            candidates.append((owned, -int(u.get("cost", 1)), uid))
        candidates.sort(reverse=True)
        for _, _, uid in candidates:
            if uid in selected:
                continue
            unit = shop_by_uuid.get(uid)
            if not unit:
                continue
            cost = int(unit.get("cost", 1))
            if cost <= budget and len(selected) < max_buys:
                selected.append(uid)
                budget -= cost

        # Then, fill using model planned buys.
        for uid in planned_buy_uuids[:max_buys]:
            if uid in selected:
                continue
            unit = shop_by_uuid.get(uid)
            if not unit:
                continue
            cost = int(unit.get("cost", 1))
            if cost <= budget and len(selected) < max_buys:
                selected.append(uid)
                budget -= cost

        return selected

    def _ensure_win_streak_fill_buy_targets(self, player_name: str, selected_uids: List[str], max_buys: int = 5) -> List[str]:
        p = self.engine.players[player_name]
        total_units = len(p.bench) + len(p.board)
        need_units = max(0, p.level - total_units)
        if need_units <= 0:
            return selected_uids

        shop_left = [u for u in p.shop if u.get("uuid", "") and u.get("uuid", "") not in selected_uids]
        shop_left.sort(key=lambda u: int(u.get("cost", 1)))
        est_spent = 0
        for uid in selected_uids:
            unit = next((x for x in p.shop if x.get("uuid", "") == uid), None)
            if unit:
                est_spent += int(unit.get("cost", 1))
        budget_left = max(0, p.gold - est_spent)

        result = selected_uids[:]
        for u in shop_left:
            if need_units <= 0 or len(result) >= max_buys:
                break
            cost = int(u.get("cost", 1))
            if cost > budget_left:
                continue
            result.append(u.get("uuid", ""))
            budget_left -= cost
            need_units -= 1
        return result

    def _normalize_econ_decision(self, player_name: str, stage_num: int, streak_plan: str, data: Dict) -> Dict:
        p = self.engine.players[player_name]
        action = data.get("economy_action", "none")
        if action not in {"save", "refresh_shop", "buy_xp", "none"}:
            action = "none"

        xp_buy_times = int(data.get("xp_buy_times", 1 if action == "buy_xp" else 0) or 0)
        reroll_times = int(data.get("reroll_times", 0) or 0)
        xp_buy_times = max(0, min(4, xp_buy_times))
        reroll_times = max(0, min(5, reroll_times))

        # 连胜：优先提人口再小D，保证上限和战力密度。
        if streak_plan == "win_streak":
            target_level = min(9, stage_num + 3)
            if p.level < target_level and p.gold >= 16:
                xp_buy_times = max(xp_buy_times, 1)
            if p.level < 8 and p.gold >= 32:
                xp_buy_times = max(xp_buy_times, 2)
            if p.gold >= 26 and xp_buy_times == 0:
                reroll_times = max(reroll_times, 1)

        # 连败：高血量保经济，低血量转稳血（可提人口/可D）。
        if streak_plan == "lose_streak":
            if p.hp > 60:
                xp_buy_times = 0
                reroll_times = 0
            elif p.hp > 40:
                if p.gold >= 30 and p.level < min(8, stage_num + 2):
                    xp_buy_times = max(xp_buy_times, 1)
                reroll_times = min(reroll_times, 1)
            else:
                reroll_times = max(reroll_times, 2)
                if p.gold >= 24 and p.level < min(8, stage_num + 2):
                    xp_buy_times = max(xp_buy_times, 1)

        reserve_gold = 20 if streak_plan == "lose_streak" and p.hp > 50 else 10
        max_spend = max(0, p.gold - reserve_gold)
        while xp_buy_times * 4 + reroll_times * 2 > max_spend:
            if reroll_times > 0:
                reroll_times -= 1
                continue
            if xp_buy_times > 0:
                xp_buy_times -= 1
                continue
            break

        if xp_buy_times > 0:
            action = "buy_xp"
        elif reroll_times > 0:
            action = "refresh_shop"
        else:
            action = "save"

        return {
            "economy_action": action,
            "xp_buy_times": xp_buy_times,
            "reroll_times": reroll_times,
        }

    async def report_stage_summary(self, stage_num: int) -> None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        lines = [f"阶段{stage_num}结束 - 全体棋手状态"]
        players_payload = []

        for name in self.engine.seat_order:
            p = self.engine.players[name]
            board_units = [u.get("name", "") for u in p.board]
            lineup = []
            for u in p.board:
                eq = u.get("equipped_items", [])
                eq_text = f" 装备[{', '.join(eq)}]" if eq else ""
                lineup.append(f"{self._display_unit_name(u.get('name', ''))}({int(u.get('star', 1))}星){eq_text}")
            trait_summary = self._get_trait_activation_summary(p.board)
            trait_text = []
            for t in trait_summary:
                if t["active_tier"] > 0:
                    if t["next_tier"] > 0:
                        trait_text.append(f"{t['trait']}:{t['count']}(激活{t['active_tier']}，下一级{t['next_tier']})")
                    else:
                        trait_text.append(f"{t['trait']}:{t['count']}(激活{t['active_tier']})")
                else:
                    trait_text.append(f"{t['trait']}:{t['count']}")
            lines.append(
                f"- {name}：等级{p.level}，血量{p.hp}，场上阵容={lineup or ['空']}，羁绊={trait_text or ['无']}"
            )
            players_payload.append(
                {
                    "player": name,
                    "level": p.level,
                    "hp": p.hp,
                    "is_alive": p.is_alive,
                    "board_units": board_units,
                    "board_lineup": lineup,
                    "traits": trait_summary,
                }
            )

        summary = "\n".join(lines)
        await self.broadcast(summary)
        self._append_round_log(f"[{timestamp}] {summary}")
        self._append_json_log(
            {
                "event": "stage_summary",
                "timestamp": timestamp,
                "stage": stage_num,
                "players": players_payload,
            }
        )

    def _auto_craft_items_for_player(self, player_name: str, max_crafts: int = 2) -> List[Dict]:
        if not self.item_rag_enabled:
            return []
        p = self.engine.players[player_name]
        crafted = []
        for _ in range(max_crafts):
            rec = self.item_rag.craft_one_from_inventory(p.components)
            if not rec:
                break
            p.items.append(rec["name"])
            crafted.append(
                {
                    "name": rec["name"],
                    "raw_name": rec.get("raw_name", ""),
                    "api_name": rec.get("api_name", ""),
                    "recipe": rec.get("composition", []),
                }
            )
        return crafted

    def _get_trait_counts(self, units: List[Dict]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        seen_names = set()
        for unit in units:
            unit_name = unit.get("name", "")
            if unit_name in seen_names:
                continue
            seen_names.add(unit_name)
            for trait in unit.get("traits", []):
                counts[trait] = counts.get(trait, 0) + 1
        return counts

    def _trait_breakpoint_gain(self, before_count: int, trait_name: str) -> float:
        # Bonus when a candidate unit pushes trait count across configured thresholds.
        after_count = before_count + 1
        cfg = DECISION_SCORING_CONFIG.get("shop_recommendation", {}).get(
            "trait_breakpoint_gain", {2: 3.0, 4: 6.0, 6: 10.0}
        )
        score_bands = sorted((int(k), float(v)) for k, v in cfg.items())

        def threshold_score(threshold: int) -> float:
            val = 0.0
            for base_threshold, base_val in score_bands:
                if threshold >= base_threshold:
                    val = base_val
            return val

        thresholds = TRAIT_BREAKPOINTS.get(trait_name, [k for k, _ in score_bands])
        gain = 0.0
        for threshold in thresholds:
            if before_count < threshold <= after_count:
                gain += threshold_score(threshold)
        return gain

    def _recommend_shop_units(self, player_name: str, top_k: int = 3) -> List[Dict]:
        player = self.engine.players[player_name]
        current_units = player.bench + player.board
        trait_counts = self._get_trait_counts(current_units)
        star_progress = self.engine.get_star_progress(player_name)
        shop_cfg = DECISION_SCORING_CONFIG.get("shop_recommendation", {})
        star_cfg = shop_cfg.get("star_upgrade_base_gain", {"one_copy": 4.0, "two_copy": 10.0})
        weights = shop_cfg.get(
            "weights",
            {
                "star_upgrade": 2.8,
                "trait_breakpoint": 2.6,
                "trait_synergy": 3.0,
                "cost": 1.8,
                "hp": 0.001,
                "ad": 0.01,
            },
        )

        scored = []
        for unit in player.shop:
            traits = unit.get("traits", [])
            synergy = sum(trait_counts.get(t, 0) for t in traits)
            breakpoint_gain = sum(self._trait_breakpoint_gain(trait_counts.get(t, 0), t) for t in traits)
            owned_1 = star_progress.get(unit.get("name", ""), {}).get(1, 0)
            star_upgrade_gain = (
                float(star_cfg.get("two_copy", 10.0))
                if owned_1 >= 2
                else (float(star_cfg.get("one_copy", 4.0)) if owned_1 == 1 else 0.0)
            )
            hp = int(unit.get("base_hp", 600))
            ad = int(unit.get("base_ad", 50))
            cost = int(unit.get("cost", 1))
            score = (
                star_upgrade_gain * float(weights.get("star_upgrade", 2.8))
                + breakpoint_gain * float(weights.get("trait_breakpoint", 2.6))
                + synergy * float(weights.get("trait_synergy", 3.0))
                + cost * float(weights.get("cost", 1.8))
                + hp * float(weights.get("hp", 0.001))
                + ad * float(weights.get("ad", 0.01))
            )
            scored.append((score, unit, synergy, breakpoint_gain, star_upgrade_gain))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "uuid": u.get("uuid", ""),
                "name": u.get("name", ""),
                "cost": int(u.get("cost", 1)),
                "traits": u.get("traits", []),
                "synergy": sy,
                "breakpoint_gain": bg,
                "star_upgrade_gain": sg,
            }
            for _, u, sy, bg, sg in scored[:top_k]
        ]

    def _decide_streak_plan_auto(self, player_name: str, stage_num: int) -> str:
        player = self.engine.players[player_name]
        alive = self.engine.get_alive_players()
        if not alive:
            return "lose_streak"

        powers = [self.engine.players[n].board_power() for n in alive]
        my_power = player.board_power() if player.board else sum(int(u.get("cost", 1)) for u in player.bench[: max(1, min(3, len(player.bench)))])
        avg_power = sum(powers) / max(1, len(powers))

        # 倾向连败：前中期、血量健康、战力不明显领先时默认养经济。
        profile = player.personality_profile or ""
        lose_bias = 0
        if stage_num <= 4:
            lose_bias += 2
        if player.streak < 0:
            lose_bias += 2
        if player.hp >= 40:
            lose_bias += 1
        if player.gold < 35:
            lose_bias += 1
        if my_power <= avg_power * 1.08:
            lose_bias += 1
        if "连败" in profile or "贪经济" in profile or "后期" in profile:
            lose_bias += 2

        # 明显强势局 or 残血保命局仍优先争连胜。
        if my_power >= avg_power * 1.25:
            return "win_streak"
        if player.hp <= 25:
            return "win_streak"
        return "lose_streak" if lose_bias >= 3 else "win_streak"

    def _get_star_focus_units(self, player_name: str) -> List[Dict]:
        progress = self.engine.get_star_progress(player_name)
        focus = []
        for name, stars in progress.items():
            one = stars.get(1, 0)
            two = stars.get(2, 0)
            if one >= 2 or two >= 2:
                focus.append({"name": name, "one_star": one, "two_star": two})
        focus.sort(key=lambda x: (x["two_star"], x["one_star"]), reverse=True)
        return focus[:6]

    def _protected_sell_uuids(self, player_name: str) -> set:
        player = self.engine.players[player_name]
        sell_cfg = DECISION_SCORING_CONFIG.get("sell_protection", {})
        protect_star = int(sell_cfg.get("protect_if_star_at_least", 2))
        protect_count = int(sell_cfg.get("protect_if_same_name_count_at_least", 2))
        name_counts: Dict[str, int] = {}
        for u in player.bench:
            name = u.get("name", "")
            name_counts[name] = name_counts.get(name, 0) + 1

        protected = set()
        for u in player.bench:
            if int(u.get("star", 1)) >= protect_star or name_counts.get(u.get("name", ""), 0) >= protect_count:
                protected.add(u.get("uuid", ""))
        return protected

    def _append_round_log(self, text: str) -> None:
        with open(self.round_log_path, "a", encoding="utf-8") as f:
            f.write(text + "\n")

    def _append_json_log(self, payload: Dict) -> None:
        self._append_round_log(json.dumps(payload, ensure_ascii=False))

    @staticmethod
    def _component_consumed(before_components: List[str], after_components: List[str]) -> List[str]:
        before = Counter(before_components)
        after = Counter(after_components)
        consumed: List[str] = []
        for name, cnt in before.items():
            delta = cnt - after.get(name, 0)
            if delta > 0:
                consumed.extend([name] * delta)
        return consumed

    async def report_round_player_rolls(
        self,
        stage_num: int,
        round_in_stage: int,
        round_records: Dict[str, Dict],
        alive_order,
        combat_results: List[Dict],
    ) -> None:
        lines = [f"第{stage_num}阶段-第{round_in_stage}回合战报"]
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        for name in alive_order:
            rec = round_records.get(name, {})
            remaining_gold = rec.get("remaining_gold", self.engine.players[name].gold)
            current_level = rec.get("current_level", self.engine.players[name].level)
            start_gold = rec.get("gold_start", 0)
            post_income_gold = rec.get("gold_after_income", remaining_gold)
            xp_round_gain = rec.get("round_xp_gain", 0)
            xp_buy_count = rec.get("xp_buy_actual", 0)
            xp_buy_gain = xp_buy_count * 4
            income_base = rec.get("income_base", 0)
            income_interest = rec.get("income_interest", 0)
            income_streak = rec.get("income_streak_bonus", 0)
            xp_buy_req = rec.get("xp_buy_requested", 0)
            xp_buy_act = rec.get("xp_buy_actual", 0)
            d_req = rec.get("reroll_requested", 0)
            d_act = rec.get("reroll_actual", 0)
            streak_plan = rec.get("streak_plan", "auto")
            streak_plan_label = self._display_streak_plan(streak_plan)
            bought_units = [
                f"{u.get('name_display', u.get('name', ''))}({int(u.get('star', 1))}星)"
                for u in rec.get("buy_success_units", [])
                if u.get("name")
            ]
            bought_text = "、".join(bought_units) or "无"
            crafted_names = [x.get("name", "") for x in rec.get("crafted_items", []) if x.get("name")]
            crafted = "、".join(crafted_names) or "无"
            gained_components = rec.get("components_gained", [])
            gained_text = "、".join(gained_components) or "无"
            consumed_components = rec.get("components_consumed_by_craft", [])
            consumed_text = "、".join(consumed_components) or "无"
            remaining_components = rec.get("components_remaining", [])
            remaining_comp_text = "、".join(remaining_components) or "无"
            star_up_names = [f"{x.get('name','')} {x.get('from_star',1)}->{x.get('to_star',2)}" for x in rec.get("star_upgrades", [])]
            star_up_text = "、".join(star_up_names) or "无"
            equip_records = rec.get("equipped_items_assigned", [])
            equip_text = "、".join([f"{x.get('item_name','')}给{x.get('unit_name','')}" for x in equip_records]) or "无"
            lines.append(
                f"- {name}：当前等级{current_level}，这回合打算{streak_plan_label}。金库从{start_gold}到{post_income_gold}再到{remaining_gold}（底薪{income_base}+利息{income_interest}+连胜/连败奖励{income_streak}）。经验+{xp_round_gain}(回合)+{xp_buy_gain}(提人口)，提人口{xp_buy_req}次(实际{xp_buy_act})，D牌{d_req}次(实际{d_act})。买到{bought_text}，升星{star_up_text}，捡到散件{gained_text}，合成{crafted}（吃了{consumed_text}），装备分配{equip_text}，现在背包还剩{remaining_comp_text}。"
            )

            self._append_json_log(
                {
                    "event": "round_player",
                    "timestamp": timestamp,
                    "stage": stage_num,
                    "round_in_stage": round_in_stage,
                    "player": name,
                    "gold_start": start_gold,
                    "gold_after_income": post_income_gold,
                    "income_delta": rec.get("income_delta", 0),
                    "income_base": rec.get("income_base", 0),
                    "income_interest": rec.get("income_interest", 0),
                    "income_streak_bonus": rec.get("income_streak_bonus", 0),
                    "current_level": rec.get("current_level", self.engine.players[name].level),
                    "round_xp_gain": rec.get("round_xp_gain", 0),
                    "round_xp_before": rec.get("round_xp_before", 0),
                    "round_xp_after": rec.get("round_xp_after", 0),
                    "round_level_before": rec.get("round_level_before", 0),
                    "round_level_after": rec.get("round_level_after", 0),
                    "streak_plan": rec.get("streak_plan", "auto"),
                    "streak_plan_label": self._display_streak_plan(rec.get("streak_plan", "auto")),
                    "economy_action": rec.get("economy_action", "none"),
                    "xp_buy_requested": rec.get("xp_buy_requested", 0),
                    "xp_buy_actual": rec.get("xp_buy_actual", 0),
                    "reroll_requested": rec.get("reroll_requested", 0),
                    "reroll_actual": rec.get("reroll_actual", 0),
                    "rolled_cards": rec.get("rolled_cards", []),
                    "buy_success": rec.get("buy_success", []),
                    "buy_success_units": rec.get("buy_success_units", []),
                    "sell_success": rec.get("sell_success", []),
                    "sell_success_units": rec.get("sell_success_units", []),
                    "star_focus": rec.get("star_focus", []),
                    "star_upgrades": rec.get("star_upgrades", []),
                    "components_gained": rec.get("components_gained", []),
                    "units_gained": rec.get("units_gained", []),
                    "components_consumed_by_craft": rec.get("components_consumed_by_craft", []),
                    "components_remaining": rec.get("components_remaining", []),
                    "crafted_items": rec.get("crafted_items", []),
                    "equipped_items_assigned": rec.get("equipped_items_assigned", []),
                    "items_total": rec.get("items_total", []),
                    "remaining_gold": remaining_gold,
                    "bench_count": rec.get("bench_count", 0),
                    "board_count": rec.get("board_count", 0),
                }
            )

        self._append_json_log(
            {
                "event": "round_combat",
                "timestamp": timestamp,
                "stage": stage_num,
                "round_in_stage": round_in_stage,
                "results": combat_results,
            }
        )

        summary = "\n".join(lines)
        await self.broadcast(summary)
        self._append_round_log(f"[{timestamp}] {summary}")

    async def broadcast_round_story(self, stage_num: int, round_in_stage: int, round_records: Dict[str, Dict], alive_order) -> None:
        lines = [f"第{stage_num}阶段-第{round_in_stage}回合场边解说"]
        for name in alive_order:
            rec = round_records.get(name, {})
            buys = [
                f"{u.get('name_display', u.get('name', ''))}({int(u.get('star', 1))}星)"
                for u in rec.get("buy_success_units", [])
                if u.get("name")
            ]
            crafts = [x.get("name", "") for x in rec.get("crafted_items", []) if x.get("name")]
            gained_components = rec.get("components_gained", [])
            consumed_components = rec.get("components_consumed_by_craft", [])
            remain_components = rec.get("components_remaining", [])
            starups = [f"{x.get('name','')}升到{x.get('to_star', 2)}星" for x in rec.get("star_upgrades", [])]

            buy_text = "、".join(buys) if buys else "一张没买，先稳住"
            craft_text = f"，顺手合了{('、'.join(crafts))}" if crafts else ""
            component_gain_text = f"，又捡到{('、'.join(gained_components))}" if gained_components else ""
            component_cost_text = f"，合成时吃掉{('、'.join(consumed_components))}" if consumed_components else ""
            component_left_text = f"，背包里还揣着{('、'.join(remain_components))}" if remain_components else "，散件已经用光了"
            star_text = f"，还把{('、'.join(starups))}" if starups else ""
            streak_plan = rec.get("streak_plan", "auto")
            streak_plan_label = self._display_streak_plan(streak_plan)
            equip_records = rec.get("equipped_items_assigned", [])
            equip_text = (
                "，装备已经给到" + "、".join([f"{x.get('item_name','')}->{x.get('unit_name','')}" for x in equip_records])
                if equip_records
                else ""
            )
            lines.append(f"- {name}：这回合准备{streak_plan_label}，结果是{buy_text}{component_gain_text}{craft_text}{component_cost_text}{star_text}{equip_text}{component_left_text}。")

        await self.broadcast("\n".join(lines))

    async def broadcast(self, content: str):
        print(f"\n[系统] {content}")
        msg = Msg(name="System", role="system", content=content)
        for agent in self.agents.values():
            await agent.observe(msg)

    def build_tft_knowledge_context(self, personality_profile: str, components) -> str:
        if not self.champ_rag_enabled and not self.item_rag_enabled:
            return "未加载英雄与装备知识库。"

        profile = personality_profile or ""
        if "赌" in profile:
            champ_query = "低费 追三 前排"
            item_query = "前中期 输出装"
        elif "后期" in profile or "运营" in profile:
            champ_query = "5费 主C 主坦"
            item_query = "后期主C 神装"
        else:
            champ_query = "4费 5费 主C 转型"
            item_query = "通用输出装 坦装"

        champion_context = self.champ_rag.get_rag_context(champ_query, top_k=4) if self.champ_rag_enabled else "未加载英雄知识。"
        item_context = self.item_rag.get_rag_context(item_query, top_k=4) if self.item_rag_enabled else "未加载装备知识。"
        compose_advice = self.item_rag.get_composition_advice(components, top_k=4) if self.item_rag_enabled else "无合成建议。"

        return (
            "[英雄知识]\n"
            f"{champion_context}\n\n"
            "[装备知识]\n"
            f"{item_context}\n\n"
            "[装备合成建议]\n"
            f"{compose_advice}"
        )

    async def init_agents(self):
        await self.broadcast("正在初始化棋手风格与知识上下文...")

        for idx, (name, style_tag) in enumerate(zip(NAMES, ROLES_SETUP)):
            chaos_seed = random.randint(1, 99999)
            temp_agent = ReActAgent(
                name=f"TraitGen-{idx}",
                sys_prompt="你是云顶玩家风格设定器。",
                model=self.model,
                formatter=DashScopeMultiAgentFormatter(),
            )

            profile = "正常运营，目标前四。"
            prompt_msg = Msg(name="System", role="system", content=get_simple_trait_prompt(chaos_seed))
            try:
                res = await temp_agent(prompt_msg, structured_model=SimpleTraitModel)
                if res.metadata:
                    profile = f"风格：{res.metadata.get('style_name', '均衡')}。习惯：{res.metadata.get('action_rule', '稳健运营')}"
            except Exception:
                pass

            self.engine.players[name].personality_profile = profile
            context = self.build_tft_knowledge_context(profile, self.engine.players[name].components)

            self.agents[name] = ReActAgent(
                name=name,
                sys_prompt=get_system_prompt(name, style_tag, profile, context),
                model=self.model,
                formatter=DashScopeMultiAgentFormatter(),
            )

    async def run_round_for_player(self, name: str, stage_num: int, round_in_stage: int) -> Dict:
        player = self.engine.players[name]
        gold_start = player.gold
        round_xp_info = self.engine.gain_round_xp(name, amount=2)
        auto_streak_plan = self._decide_streak_plan_auto(name, stage_num=stage_num)
        income_detail = self.engine.apply_income(name)
        gold_after_income = player.gold
        reward = self._apply_stage_round_rewards(name, stage_num=stage_num, round_in_stage=round_in_stage)
        components_gained = reward.get("components_gained", [])
        units_gained = reward.get("units_gained", [])
        self.engine.roll_shop_for_player(name)

        shop_view = [
            f"{self._display_unit_name(u['name'])}({int(u.get('star', 1))}星,{u['cost']}费,{u['uuid']},定位={u.get('role','')},羁绊={u.get('traits',[])},技能={u.get('ability_name','')},法力={u.get('mana','')})"
            for u in player.shop
        ]
        rolled_cards = shop_view[:]
        public_state = self.engine.get_public_state()
        trait_counts = self._get_trait_counts(player.bench + player.board)
        trait_snapshot = sorted(trait_counts.items(), key=lambda x: x[1], reverse=True)
        star_focus = self._get_star_focus_units(name)
        shop_reco = self._recommend_shop_units(name, top_k=3)
        comp_hint = self.item_rag.get_composition_advice(player.components, top_k=4) if self.item_rag_enabled else "无"
        board_view = [f"{self._display_unit_name(u['name'])}({int(u.get('star', 1))}星,{u.get('uuid', '')})" for u in player.board]

        prompt = Msg(
            name="System",
            role="system",
            content=(
                f"[TFT回合决策] 玩家:{name}\n"
                f"全场状态:{public_state}\n"
                f"你的状态: Stage={stage_num}, RoundInStage={round_in_stage}, HP={player.hp}, Gold={player.gold}, Lv={player.level}, XP={player.xp}, Streak={player.streak}\n"
                f"连胜/连败金币规则: 0=0, 1=1, 2=1, 3=2, 4=2, 5+=3\n"
                f"系统建议节奏: {self._display_streak_plan(auto_streak_plan)}（根据当前弈子质量与场面强度）\n"
                f"人口上限(可上场数)={player.level}, 当前上场={len(player.board)}\n"
                f"备战区: {[self._display_unit_with_star(u) for u in player.bench]}\n"
                f"上场区: {board_view}\n"
                f"当前羁绊计数: {trait_snapshot}\n"
                f"潜在升星留牌(优先保留): {star_focus}\n"
                f"商店: {shop_view}\n"
                f"推荐购买(羁绊+属性): {shop_reco}\n"
                f"装备散件: {player.components}\n"
                f"已合成装备: {player.items}\n"
                f"合成建议:\n{comp_hint}\n"
                "你可以出售备战区或上场区弈子来换金币。请明确给出 xp_buy_times（决定提人口时机）与 reroll_times（决定D牌时机）。"
            ),
        )

        data = None
        for _ in range(3):
            try:
                res = await self.agents[name](prompt, structured_model=ActionModel)
                data = res.metadata
                break
            except Exception:
                continue

        if not data:
            fallback_buy_uuids = []
            remain_gold = player.gold
            for cand in shop_reco:
                c = int(cand.get("cost", 1))
                if c <= remain_gold:
                    fallback_buy_uuids.append(cand.get("uuid", ""))
                    remain_gold -= c
            data = {
                "action_type": "economy",
                "economy_action": "save",
                "buy_unit_uuids": [u for u in fallback_buy_uuids if u][:3],
                "sell_unit_uuids": [],
                "xp_buy_times": 0,
                "reroll_times": 0,
                "streak_plan": auto_streak_plan,
                "board_plan": [],
                "reasoning": "fallback",
            }

        econ_action = data.get("economy_action", "none")
        streak_plan = data.get("streak_plan", "auto")
        if streak_plan not in {"auto", "win_streak", "lose_streak"}:
            streak_plan = "auto"
        if streak_plan == "auto":
            streak_plan = auto_streak_plan

        econ_ctrl = self._normalize_econ_decision(name, stage_num=stage_num, streak_plan=streak_plan, data=data)
        econ_action = econ_ctrl.get("economy_action", "save")
        xp_buy_requested = int(econ_ctrl.get("xp_buy_times", 0))
        reroll_requested = int(econ_ctrl.get("reroll_times", 0))

        buy_success = []
        buy_success_units = []
        sell_success = []
        sell_success_units = []
        reroll_actual = 0
        xp_buy_actual = 0

        for _ in range(min(xp_buy_requested, 4)):
            if self.engine.buy_xp(name):
                xp_buy_actual += 1

        for _ in range(min(reroll_requested, 5)):
            if not self.engine.refresh_shop(name):
                break
            reroll_actual += 1

        buy_targets = self._prioritize_two_star_buys(name, data.get("buy_unit_uuids", []), max_buys=5)
        if streak_plan == "win_streak":
            buy_targets = self._ensure_win_streak_fill_buy_targets(name, buy_targets, max_buys=5)
        for uid in buy_targets:
            unit_info = next((u for u in player.shop if u.get("uuid") == uid), None)
            if self.engine.buy_unit(name, uid):
                buy_success.append(uid)
                if unit_info:
                    raw_name = unit_info.get("name", "")
                    buy_success_units.append(
                        {
                            "uuid": unit_info.get("uuid", ""),
                            "name": raw_name,
                            "name_zh": self.zh_name_map.get(self._normalize_name_key(raw_name), ""),
                            "name_display": self._display_unit_name(raw_name),
                            "star": int(unit_info.get("star", 1)),
                            "cost": int(unit_info.get("cost", 1)),
                        }
                    )

        protected_sell = self._protected_sell_uuids(name)
        for uid in data.get("sell_unit_uuids", [])[:5]:
            if uid in protected_sell:
                continue
            sell_info = next((u for u in player.bench if u.get("uuid") == uid), None)
            sell_zone = "bench"
            if not sell_info:
                sell_info = next((u for u in player.board if u.get("uuid") == uid), None)
                sell_zone = "board"
            if self.engine.sell_unit(name, uid):
                sell_success.append(uid)
                if sell_info:
                    sell_success_units.append(
                        {
                            "uuid": sell_info.get("uuid", ""),
                            "name": sell_info.get("name", ""),
                            "cost": int(sell_info.get("cost", 1)),
                            "star": int(sell_info.get("star", 1)),
                            "zone": sell_zone,
                        }
                    )

        components_before_craft = player.components[:]
        crafted_items = self._auto_craft_items_for_player(name, max_crafts=2)
        components_after_craft = player.components[:]
        components_consumed_by_craft = self._component_consumed(components_before_craft, components_after_craft)
        star_upgrades = self.engine.trigger_star_upgrades(name)

        self.engine.auto_deploy(name, streak_plan=streak_plan)
        equipped_items_assigned = self._auto_assign_items_for_player(name)
        return {
            "rolled_cards": rolled_cards,
            "gold_start": gold_start,
            "gold_after_income": gold_after_income,
            "income_delta": gold_after_income - gold_start,
            "income_base": income_detail.get("base_income", 0),
            "income_interest": income_detail.get("interest", 0),
            "income_streak_bonus": income_detail.get("streak_bonus", 0),
            "current_level": player.level,
            "round_xp_gain": round_xp_info.get("xp_gained", 0),
            "round_xp_before": round_xp_info.get("xp_before", 0),
            "round_xp_after": round_xp_info.get("xp_after", 0),
            "round_level_before": round_xp_info.get("level_before", player.level),
            "round_level_after": round_xp_info.get("level_after", player.level),
            "streak_plan": streak_plan,
            "economy_action": econ_action,
            "xp_buy_requested": xp_buy_requested,
            "xp_buy_actual": xp_buy_actual,
            "reroll_requested": reroll_requested,
            "reroll_actual": reroll_actual,
            "buy_success": buy_success,
            "buy_success_units": buy_success_units,
            "sell_success": sell_success,
            "sell_success_units": sell_success_units,
            "star_focus": star_focus,
            "star_upgrades": star_upgrades,
            "components_gained": components_gained,
            "units_gained": units_gained,
            "components_consumed_by_craft": components_consumed_by_craft,
            "components_remaining": player.components[:],
            "crafted_items": crafted_items,
            "equipped_items_assigned": equipped_items_assigned,
            "items_total": player.items[:],
            "remaining_gold": player.gold,
            "bench_count": len(player.bench),
            "board_count": len(player.board),
        }

    async def resolve_combat_phase(self, stage_num: int, round_in_stage: int) -> List[Dict]:
        pairs = self.engine.pairings_for_round()
        if not pairs:
            return []

        combat_results = []

        for left, right in pairs:
            result = self.engine.resolve_battle(left, right, stage_num=stage_num)
            combat_results.append(
                {
                    "left": left,
                    "right": right,
                    "winner": result["winner"],
                    "loser": result["loser"],
                    "damage": result["damage"],
                    "base_damage": result.get("base_damage", 0),
                    "survivor_star_sum": result.get("survivor_star_sum", 0),
                }
            )
            await self.broadcast(
                f"第{stage_num}阶段-第{round_in_stage}回合战斗: {result['winner']} 击败 {result['loser']}，造成 {result['damage']} 伤害（基础{result.get('base_damage',0)} + 存活弈子{result.get('survivor_star_sum',0)}）。"
            )
            if not self.engine.players[result["loser"]].is_alive:
                await self.broadcast(f"{result['loser']} 被淘汰。")

        return combat_results

    async def fast_forward_stage_one(self) -> None:
        """Skip stage 1 combats and only aggregate gained gold/components."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        await self.broadcast("第一阶段采用快速结算：每位棋手固定获得10金币价值（金币或弈子）+ 3个随机散件。")

        aggregate: Dict[str, Dict] = {
            n: {
                "gold_gain": 0,
                "unit_value_gain": 0,
                "total_value": 10,
                "units_gained": [],
                "components_gained": [],
            }
            for n in self.engine.get_alive_players()
        }

        alive = self.engine.get_alive_players()
        for name in alive:
            round_xp_info = self.engine.gain_round_xp(name, amount=2 * ROUNDS_PER_STAGE)
            package = self._grant_stage1_value_package(name, total_value=10, max_unit_value=5, max_unit_cost=3)
            components = self._grant_components_for_round(name, count=3)
            aggregate[name]["gold_gain"] = package.get("gold_gained", 0)
            aggregate[name]["unit_value_gain"] = package.get("unit_value_gained", 0)
            aggregate[name]["units_gained"] = package.get("units_gained", [])
            aggregate[name]["components_gained"] = components
            aggregate[name]["xp_gained"] = round_xp_info.get("xp_gained", 0)
            aggregate[name]["level_after"] = round_xp_info.get("level_after", self.engine.players[name].level)

        lines = ["第一阶段快速汇总"]
        players_payload = []
        for name in self.engine.seat_order:
            p = self.engine.players[name]
            rec = aggregate.get(
                name,
                {
                    "gold_gain": 0,
                    "unit_value_gain": 0,
                    "units_gained": [],
                    "components_gained": [],
                    "xp_gained": 0,
                    "level_after": p.level,
                },
            )
            gained_comp = rec.get("components_gained", [])
            comp_text = "、".join(gained_comp) if gained_comp else "无"
            gained_units = [self._display_unit_with_star(u) for u in rec.get("units_gained", [])]
            units_text = "、".join(gained_units) if gained_units else "无"
            lines.append(
                f"- {name}：第一阶段礼包=10价值（金币{rec.get('gold_gain', 0)} + 弈子价值{rec.get('unit_value_gain', 0)}，弈子价值上限5且仅3费及以下），发到弈子{units_text}，散件{comp_text}，经验+{rec.get('xp_gained', 0)}，当前等级{rec.get('level_after', p.level)}，当前金币{p.gold}。"
            )
            players_payload.append(
                {
                    "player": name,
                    "stage1_gold_gain": rec.get("gold_gain", 0),
                    "stage1_unit_value_gain": rec.get("unit_value_gain", 0),
                    "stage1_units_gained": [u.get("name", "") for u in rec.get("units_gained", [])],
                    "stage1_components_gained": gained_comp,
                    "stage1_unit_value_cap": rec.get("unit_value_cap", 5),
                    "stage1_unit_cost_cap": rec.get("unit_cost_cap", 3),
                    "stage1_total_value": rec.get("total_value", 10),
                    "stage1_xp_gained": rec.get("xp_gained", 0),
                    "stage1_level_after": rec.get("level_after", p.level),
                    "gold_after_stage1": p.gold,
                }
            )

        summary = "\n".join(lines)
        await self.broadcast(summary)
        self._append_round_log(f"[{timestamp}] {summary}")
        self._append_json_log(
            {
                "event": "stage1_fast_forward",
                "timestamp": timestamp,
                "stage": 1,
                "players": players_payload,
            }
        )

    async def reflection_phase(self, stage_num: int, round_in_stage: int):
        for name in self.engine.get_alive_players():
            msg = Msg(
                name="System",
                role="system",
                content=(
                    f"第{stage_num}阶段-第{round_in_stage}回合结束，请复盘并给出下一回合策略。\n"
                    f"当前公开状态: {self.engine.get_public_state()}"
                ),
            )
            try:
                res = await self.agents[name](msg, structured_model=ReflectionModel)
                if res.metadata:
                    self.belief_states[name] = res.metadata.get("next_round_strategy", "稳健运营")
            except Exception:
                pass

    async def run_tft_demo(self):
        await self.init_agents()
        await self.broadcast("TFT Demo 开始。")

        for stage_num in range(1, TOTAL_STAGES + 1):
            if len(self.engine.get_alive_players()) <= 1:
                break

            await self.broadcast(f"========== 第 {stage_num} 阶段 ==========")

            if stage_num == 1:
                await self.fast_forward_stage_one()
                await self.report_stage_summary(stage_num)
                continue

            for round_in_stage in range(1, ROUNDS_PER_STAGE + 1):
                alive = self.engine.get_alive_players()
                if len(alive) <= 1:
                    break

                await self.broadcast(f"---- 第{stage_num}阶段 第{round_in_stage}回合 ----")

                round_records: Dict[str, Dict] = {}
                for name in alive:
                    round_records[name] = await self.run_round_for_player(name, stage_num, round_in_stage)

                await self.broadcast_round_story(stage_num, round_in_stage, round_records, alive)

                combat_results: List[Dict] = []
                if round_in_stage == ROUNDS_PER_STAGE:
                    await self.broadcast("本回合为打野回合：发放随机弈子与散件奖励，不进行玩家间对战。")
                else:
                    combat_results = await self.resolve_combat_phase(stage_num, round_in_stage)

                await self.reflection_phase(stage_num, round_in_stage)
                await self.report_round_player_rolls(stage_num, round_in_stage, round_records, alive, combat_results)

            await self.report_stage_summary(stage_num)

        winner = self.engine.check_win()
        if winner:
            await self.broadcast(f"游戏结束: {winner}")
        else:
            ranking = sorted(self.engine.players.keys(), key=lambda n: self.engine.players[n].hp, reverse=True)
            await self.broadcast(f"达到最大回合，按血量排名: {ranking}")

    async def run(self):
        await self.run_tft_demo()


if __name__ == "__main__":
    asyncio.run(TFTGame().run())
