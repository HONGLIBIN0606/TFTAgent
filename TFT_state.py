# -*- coding: utf-8 -*-
"""TFT state engine."""

import random
import uuid
from typing import Dict, List, Optional, Tuple

from TFT_config import DECISION_SCORING_CONFIG, ECONOMY_CONFIG, LEVEL_CONFIG, SHOP_CONFIG, TRAIT_BREAKPOINTS, generate_unit_pool


class PlayerState:
    def __init__(self, name: str, style: str):
        self.name = name
        self.style = style

        self.max_hp = 100
        self.hp = 100
        self.gold = ECONOMY_CONFIG["start_gold"]
        self.level = 3
        self.xp = 0
        self.streak = 0

        self.bench: List[Dict] = []
        self.board: List[Dict] = []
        self.shop: List[Dict] = []
        self.components: List[str] = []
        self.items: List[str] = []

        self.is_alive = True
        self.personality_profile = ""

    def board_power(self) -> int:
        units = self.board if self.board else self.bench
        return sum(int(u.get("cost", 1)) * int(u.get("star", 1)) for u in units)


class GameEngine:
    def __init__(self, player_names: List[str], styles: List[str]):
        self.unit_pool = generate_unit_pool()
        self.players: Dict[str, PlayerState] = {}
        self.seat_order = list(player_names)

        for name, style in zip(player_names, styles):
            self.players[name] = PlayerState(name, style)

    def _build_shop_offer_pool(self, pool_size: int = 50, level: Optional[int] = None) -> List[Dict]:
        """Build a 50-card offer pool by level odds for the current round."""
        pool: List[Dict] = []
        ref_level = level if level is not None else LEVEL_CONFIG.get("max_level", 10)
        odds = SHOP_CONFIG["level_odds"].get(ref_level, SHOP_CONFIG["level_odds"][8])
        costs = [1, 2, 3, 4, 5]
        allowed_costs = [c for c, w in zip(costs, odds) if float(w) > 0]
        if not allowed_costs:
            allowed_costs = costs
        allowed_weights = [odds[costs.index(c)] for c in allowed_costs]

        by_cost: Dict[int, List[Dict]] = {i: [] for i in costs}
        for unit in self.unit_pool:
            by_cost[int(unit.get("cost", 1))].append(unit)

        for _ in range(pool_size):
            target_cost = random.choices(allowed_costs, weights=allowed_weights, k=1)[0]
            bucket = by_cost.get(target_cost) or []
            if not bucket:
                fallback = [u for u in self.unit_pool if int(u.get("cost", 1)) in allowed_costs]
                if not fallback:
                    fallback = self.unit_pool
                if not fallback:
                    break
                pool.append(random.choice(fallback))
                continue
            pool.append(random.choice(bucket))
        return pool

    def get_alive_players(self) -> List[str]:
        return [n for n in self.seat_order if self.players[n].is_alive]

    def _streak_bonus(self, streak: int) -> int:
        streak_abs = min(abs(streak), 5)
        if streak > 0:
            table = ECONOMY_CONFIG.get("win_streak_bonus", [0, 1, 1, 2, 2, 3])
            idx = min(streak_abs, len(table) - 1)
            return int(table[idx])
        if streak < 0:
            table = ECONOMY_CONFIG.get("lose_streak_bonus", [0, 1, 1, 2, 2, 3])
            idx = min(streak_abs, len(table) - 1)
            return int(table[idx])
        return 0

    def apply_income(self, player_name: str) -> Dict[str, int]:
        p = self.players[player_name]
        interest = min(
            (p.gold // 10) * ECONOMY_CONFIG["interest_per_10_gold"],
            ECONOMY_CONFIG["interest_cap"],
        )

        streak_bonus = self._streak_bonus(p.streak)
        base_income = int(ECONOMY_CONFIG["base_income"])
        delta = base_income + int(interest) + int(streak_bonus)
        p.gold += delta
        return {
            "base_income": base_income,
            "interest": int(interest),
            "streak_bonus": int(streak_bonus),
            "total_income": int(delta),
        }

    def roll_shop_for_player(self, player_name: str, slots: Optional[int] = None) -> List[Dict]:
        p = self.players[player_name]
        offer_pool_size = int(DECISION_SCORING_CONFIG.get("shop_offer_pool_size", 50))
        offer_pool = self._build_shop_offer_pool(pool_size=offer_pool_size, level=p.level)
        target_slots = slots or SHOP_CONFIG["slots"]
        if not offer_pool:
            p.shop = []
            return p.shop

        p.shop = [dict(random.choice(offer_pool)) for _ in range(target_slots)]
        return p.shop

    def _apply_star_upgrades(self, player_name: str) -> List[Dict]:
        """Auto-combine 3 same-name same-star units on bench. Returns upgrade events."""
        p = self.players[player_name]
        events: List[Dict] = []

        upgraded = True
        while upgraded:
            upgraded = False
            grouped: Dict[Tuple[str, int], List[int]] = {}
            for idx, unit in enumerate(p.bench):
                key = (unit.get("name", ""), int(unit.get("star", 1)))
                grouped.setdefault(key, []).append(idx)

            for (name, star), indices in grouped.items():
                if star >= 3 or len(indices) < 3:
                    continue

                consume = sorted(indices[:3], reverse=True)
                base = dict(p.bench[consume[0]])
                for i in consume:
                    p.bench.pop(i)

                base["star"] = star + 1
                base["uuid"] = str(uuid.uuid4())[:8]
                p.bench.append(base)
                events.append({"name": name, "from_star": star, "to_star": star + 1})
                upgraded = True
                break

        return events

    def get_star_progress(self, player_name: str) -> Dict[str, Dict[int, int]]:
        p = self.players[player_name]
        progress: Dict[str, Dict[int, int]] = {}
        for unit in p.bench:
            name = unit.get("name", "")
            star = int(unit.get("star", 1))
            progress.setdefault(name, {})
            progress[name][star] = progress[name].get(star, 0) + 1
        return progress

    def trigger_star_upgrades(self, player_name: str) -> List[Dict]:
        return self._apply_star_upgrades(player_name)

    def _add_xp(self, p: PlayerState, amount: int) -> int:
        """Add xp with carry-over leveling. Returns levels gained."""
        if amount <= 0 or p.level >= LEVEL_CONFIG["max_level"]:
            return 0

        p.xp += int(amount)
        gained = 0
        while p.level < LEVEL_CONFIG["max_level"]:
            need = LEVEL_CONFIG["xp_to_level"].get(p.level, 9999)
            if need <= 0 or p.xp < need:
                break
            p.xp -= need
            p.level += 1
            gained += 1

        if p.level >= LEVEL_CONFIG["max_level"]:
            p.xp = 0
        return gained

    def gain_round_xp(self, player_name: str, amount: int = 2) -> Dict[str, int]:
        p = self.players[player_name]
        level_before = p.level
        xp_before = p.xp
        levels_gained = self._add_xp(p, amount)
        return {
            "xp_gained": int(amount),
            "xp_before": int(xp_before),
            "xp_after": int(p.xp),
            "level_before": int(level_before),
            "level_after": int(p.level),
            "levels_gained": int(levels_gained),
        }

    def buy_xp(self, player_name: str) -> bool:
        p = self.players[player_name]
        if p.level >= LEVEL_CONFIG["max_level"]:
            return False
        if p.gold < ECONOMY_CONFIG["xp_buy_cost"]:
            return False

        p.gold -= ECONOMY_CONFIG["xp_buy_cost"]
        self._add_xp(p, ECONOMY_CONFIG["xp_gain_per_buy"])
        return True

    def refresh_shop(self, player_name: str) -> bool:
        p = self.players[player_name]
        if p.gold < ECONOMY_CONFIG["shop_refresh_cost"]:
            return False
        p.gold -= ECONOMY_CONFIG["shop_refresh_cost"]
        self.roll_shop_for_player(player_name)
        return True

    def buy_unit(self, player_name: str, unit_uuid: str) -> bool:
        p = self.players[player_name]
        unit = next((u for u in p.shop if u.get("uuid") == unit_uuid), None)
        if not unit:
            return False

        cost = int(unit.get("cost", 1))
        if p.gold < cost:
            return False

        p.gold -= cost
        p.bench.append(dict(unit))
        self._apply_star_upgrades(player_name)
        return True

    def sell_unit(self, player_name: str, unit_uuid: str) -> bool:
        p = self.players[player_name]
        for i, unit in enumerate(p.bench):
            if unit.get("uuid") == unit_uuid:
                p.gold += int(unit.get("cost", 1))
                p.bench.pop(i)
                return True
        for i, unit in enumerate(p.board):
            if unit.get("uuid") == unit_uuid:
                p.gold += int(unit.get("cost", 1))
                p.board.pop(i)
                return True
        return False

    def auto_deploy(self, player_name: str, streak_plan: str = "auto") -> None:
        p = self.players[player_name]
        if not p.bench:
            p.board = []
            return

        cap = max(1, min(p.level, 10))

        trait_counter: Dict[str, int] = {}
        seen_names = set()
        for unit in p.bench:
            unit_name = unit.get("name", "")
            if unit_name in seen_names:
                continue
            seen_names.add(unit_name)
            for trait in unit.get("traits", []):
                trait_counter[trait] = trait_counter.get(trait, 0) + 1

        deploy_cfg = DECISION_SCORING_CONFIG.get("auto_deploy", {})
        tier_bonus_cfg = deploy_cfg.get("trait_tier_bonus", {2: 3.0, 4: 7.0, 6: 12.0})
        weights = deploy_cfg.get(
            "weights",
            {
                "trait_breakpoint": 2.2,
                "trait_synergy": 2.4,
                "cost": 2.0,
                "star": 1.5,
                "hp": 0.001,
                "ad": 0.01,
            },
        )
        sorted_tiers = sorted((int(k), float(v)) for k, v in tier_bonus_cfg.items())

        def threshold_score(threshold: int) -> float:
            # Map arbitrary trait thresholds (e.g. 3/5/7) to configured score bands.
            val = 0.0
            for base_threshold, base_val in sorted_tiers:
                if threshold >= base_threshold:
                    val = base_val
            return val

        def trait_tier_bonus(trait_name: str, count: int) -> float:
            breakpoints = TRAIT_BREAKPOINTS.get(trait_name, [t for t, _ in sorted_tiers])
            achieved = 0
            for bp in breakpoints:
                if count >= bp:
                    achieved = bp
            if achieved <= 0:
                return 0.0
            return threshold_score(achieved)

        def unit_score(unit: Dict) -> float:
            traits = unit.get("traits", [])
            trait_synergy = sum(trait_counter.get(t, 0) for t in traits)
            trait_breakpoint = sum(trait_tier_bonus(t, trait_counter.get(t, 0)) for t in traits)
            cost = int(unit.get("cost", 1))
            star = int(unit.get("star", 1))
            hp = int(unit.get("base_hp", 600))
            ad = int(unit.get("base_ad", 50))
            # Prefer activated trait tiers first, then base synergy and quality stats.
            return (
                trait_breakpoint * float(weights.get("trait_breakpoint", 2.2))
                + trait_synergy * float(weights.get("trait_synergy", 2.4))
                + cost * float(weights.get("cost", 2.0))
                + star * float(weights.get("star", 1.5))
                + hp * float(weights.get("hp", 0.001))
                + ad * float(weights.get("ad", 0.01))
            )

        ranked = sorted(p.bench, key=unit_score, reverse=True)
        if streak_plan == "win_streak":
            p.board = ranked[:cap]
            return
        if streak_plan == "lose_streak":
            if p.hp > 70:
                weak_cap = max(1, cap - 2)
            elif p.hp > 45:
                weak_cap = max(1, cap - 1)
            else:
                weak_cap = cap

            if weak_cap >= cap:
                p.board = ranked[:cap]
            else:
                # 连败时保留更弱单位并且不上满，低血量则回到满编稳血。
                p.board = sorted(ranked[-weak_cap:], key=unit_score)
            return
        p.board = ranked[:cap]

    def pairings_for_round(self) -> List[Tuple[str, str]]:
        alive = self.get_alive_players()
        random.shuffle(alive)

        if len(alive) % 2 == 1:
            alive.pop()

        return [(alive[i], alive[i + 1]) for i in range(0, len(alive), 2)]

    @staticmethod
    def _stage_base_damage(stage_num: int) -> int:
        # 近似真实 TFT：阶段越高基础伤害越高。
        if stage_num <= 2:
            return 1
        if stage_num == 3:
            return 2
        if stage_num == 4:
            return 3
        if stage_num == 5:
            return 5
        if stage_num == 6:
            return 8
        return 10

    @staticmethod
    def _estimate_survivor_star_sum(winner_units: List[Dict], winner_power: int, loser_power: int) -> int:
        if not winner_units:
            return 0
        total = max(1, winner_power + loser_power)
        ratio = winner_power / total
        # 差距越大，胜方保留单位越多。
        keep_ratio = max(0.25, min(0.85, 0.2 + ratio))
        keep_count = max(1, min(len(winner_units), int(round(len(winner_units) * keep_ratio))))
        ranked = sorted(
            winner_units,
            key=lambda u: (int(u.get("star", 1)), int(u.get("cost", 1)), int(u.get("base_hp", 600))),
            reverse=True,
        )
        return sum(int(u.get("star", 1)) for u in ranked[:keep_count])

    def resolve_battle(self, left: str, right: str, stage_num: int) -> Dict[str, int]:
        lp = self.players[left].board_power() + random.randint(0, 4)
        rp = self.players[right].board_power() + random.randint(0, 4)

        if lp == rp:
            lp += random.randint(0, 1)

        winner = left if lp > rp else right
        loser = right if winner == left else left
        winner_state = self.players[winner]
        loser_state = self.players[loser]
        winner_units = winner_state.board if winner_state.board else winner_state.bench
        survivor_star_sum = self._estimate_survivor_star_sum(winner_units, max(lp, rp), min(lp, rp))
        base_damage = self._stage_base_damage(stage_num)
        damage = min(25, base_damage + survivor_star_sum)

        wp = winner_state
        lp_state = loser_state

        lp_state.hp -= damage
        wp.streak = max(1, wp.streak + 1)
        lp_state.streak = min(-1, lp_state.streak - 1)

        if lp_state.hp <= 0:
            lp_state.is_alive = False

        return {
            "winner": winner,
            "loser": loser,
            "damage": damage,
            "base_damage": base_damage,
            "survivor_star_sum": survivor_star_sum,
        }

    def get_public_state(self) -> str:
        rows = []
        for name in self.get_alive_players():
            p = self.players[name]
            rows.append(
                f"[{name}] HP:{p.hp} Gold:{p.gold} Lv:{p.level} XP:{p.xp} Bench:{len(p.bench)} Board:{len(p.board)} Streak:{p.streak}"
            )
        return " | ".join(rows)

    def check_win(self) -> Optional[str]:
        alive = self.get_alive_players()
        if len(alive) == 1:
            return f"{alive[0]} 获得冠军！"
        return None
