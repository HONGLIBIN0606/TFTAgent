import json
import os
import random
import re
import uuid
from typing import Dict, List, Optional

# ====================
# TFT Demo Global Config
# ====================

GAME_NAME = "TFTAgent Demo"
SET_NAME = "Demo Set"
SUPPORTED_PLAYER_COUNTS = [4, 8]
DEFAULT_PLAYER_COUNT = 8
DEFAULT_RANDOM_SEED = 42

ROUND_STAGES = [
    "carousel",
    "prepare",
    "combat",
    "settlement",
]

ECONOMY_CONFIG = {
    "start_gold": 2,
    "base_income": 5,
    "interest_per_10_gold": 1,
    "interest_cap": 5,
    # 0~5 连胜/连败金币：0,1,1,2,2,3
    "win_streak_bonus": [0, 1, 1, 2, 2, 3],
    "lose_streak_bonus": [0, 1, 1, 2, 2, 3],
    "shop_refresh_cost": 2,
    "xp_buy_cost": 4,
    "xp_gain_per_buy": 4,
}

SHOP_CONFIG = {
    "slots": 5,
    "level_odds": {
        1: [1.00, 0.00, 0.00, 0.00, 0.00],
        2: [1.00, 0.00, 0.00, 0.00, 0.00],
        3: [0.75, 0.25, 0.00, 0.00, 0.00],
        4: [0.55, 0.30, 0.15, 0.00, 0.00],
        5: [0.45, 0.33, 0.20, 0.02, 0.00],
        6: [0.25, 0.40, 0.30, 0.05, 0.00],
        7: [0.19, 0.30, 0.35, 0.15, 0.01],
        8: [0.16, 0.20, 0.35, 0.25, 0.04],
        9: [0.09, 0.15, 0.30, 0.30, 0.16],
        10: [0.05, 0.10, 0.20, 0.40, 0.25],
    },
}

LEVEL_CONFIG = {
    "max_level": 10,
    "xp_to_level": {
        1: 0,
        2: 2,
        3: 6,
        4: 10,
        5: 20,
        6: 36,
        7: 56,
        8: 68,
        9: 68,
        10: 0,
    },
}

DECISION_SCORING_CONFIG = {
    "shop_offer_pool_size": 50,
    "auto_deploy": {
        "trait_tier_bonus": {2: 3.0, 4: 7.0, 6: 12.0},
        "weights": {
            "trait_breakpoint": 2.2,
            "trait_synergy": 2.4,
            "cost": 2.0,
            "star": 1.5,
            "hp": 0.001,
            "ad": 0.01,
        },
    },
    "shop_recommendation": {
        "trait_breakpoint_gain": {2: 3.0, 4: 6.0, 6: 10.0},
        "star_upgrade_base_gain": {
            "one_copy": 4.0,
            "two_copy": 10.0,
        },
        "weights": {
            "star_upgrade": 2.8,
            "trait_breakpoint": 2.6,
            "trait_synergy": 3.0,
            "cost": 1.8,
            "hp": 0.001,
            "ad": 0.01,
        },
    },
    "sell_protection": {
        "protect_if_star_at_least": 2,
        "protect_if_same_name_count_at_least": 2,
    },
}

# 每个费用棋子的总卡池数量（Demo 可调）
UNIT_BAG_RULES = {
    1: 29,
    2: 22,
    3: 18,
    4: 12,
    5: 10,
}

CHAMPION_CATALOG: List[Dict] = [
    {"name": "德莱厄斯", "cost": 1, "traits": ["征服者", "战士"], "base_hp": 650, "base_ad": 55},
    {"name": "波比", "cost": 1, "traits": ["堡垒", "约德尔"], "base_hp": 700, "base_ad": 45},
    {"name": "崔丝塔娜", "cost": 2, "traits": ["炮手", "约德尔"], "base_hp": 600, "base_ad": 60},
    {"name": "卡萨丁", "cost": 2, "traits": ["术士", "虚空"], "base_hp": 650, "base_ad": 50},
    {"name": "卡特琳娜", "cost": 3, "traits": ["征服者", "裁决"], "base_hp": 700, "base_ad": 70},
    {"name": "蔚", "cost": 3, "traits": ["搏击", "执法"], "base_hp": 750, "base_ad": 65},
    {"name": "阿兹尔", "cost": 4, "traits": ["司令", "恕瑞玛"], "base_hp": 850, "base_ad": 70},
    {"name": "霞", "cost": 4, "traits": ["征服者", "射手"], "base_hp": 800, "base_ad": 75},
    {"name": "厄加特", "cost": 5, "traits": ["主宰", "战舰"], "base_hp": 1000, "base_ad": 85},
    {"name": "赛娜", "cost": 5, "traits": ["暗影", "神射"], "base_hp": 950, "base_ad": 90},
]

DEFAULT_CHAMPIONS_JSON_PATH = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "simulator", "data", "generated", "champions.json")
)
DEFAULT_SET17_MD_PATH = os.path.normpath(os.path.join(os.path.dirname(__file__), "set17_data.md"))


def load_trait_breakpoints_from_set17_markdown(path: Optional[str] = None) -> Dict[str, List[int]]:
    """Parse trait activation breakpoints from set17_data.md trait headers."""
    md_path = path or os.getenv("TFT_SET17_DATA_PATH") or DEFAULT_SET17_MD_PATH
    if not os.path.exists(md_path):
        return {}

    try:
        with open(md_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except Exception:
        return {}

    result: Dict[str, List[int]] = {}
    # Example: **Bastion** (2 / 4 / 6) — Aatrox, Poppy...
    pattern = re.compile(r"^\*\*(.+?)\*\*\s*\(([^\)]*)\)\s*—")
    for raw in lines:
        s = raw.strip()
        m = pattern.match(s)
        if not m:
            continue

        trait_name = m.group(1).strip()
        nums = sorted({int(x) for x in re.findall(r"\d+", m.group(2))})
        if nums:
            result[trait_name] = nums

    return result


TRAIT_BREAKPOINTS = load_trait_breakpoints_from_set17_markdown()

# 供 agent 人格注入使用的开局倾向
AGENT_STYLES = [
    "贪经济",
    "强运营",
    "连胜压制",
    "连败转经济",
    "赌低费追三星",
    "稳血保前四",
    "后期大成",
    "灵活转型",
]


def _weighted_cost_roll(level: int, rng: Optional[random.Random] = None) -> int:
    """按等级概率抽取费用（1~5费）。"""
    rng = rng or random
    odds = SHOP_CONFIG["level_odds"].get(level, SHOP_CONFIG["level_odds"][8])
    costs = [1, 2, 3, 4, 5]
    return rng.choices(costs, weights=odds, k=1)[0]


def _load_champion_catalog_from_json(path: Optional[str] = None) -> List[Dict]:
    """Load champions from JSON and map them to local unit fields."""
    json_path = path or os.getenv("TFT_CHAMPIONS_PATH") or DEFAULT_CHAMPIONS_JSON_PATH
    if not os.path.exists(json_path):
        return []

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            champions = json.load(f)
    except Exception:
        return []

    mapped: List[Dict] = []
    for champion in champions:
        try:
            cost = int(champion.get("cost", 0) or 0)
        except (TypeError, ValueError):
            continue

        if cost not in UNIT_BAG_RULES:
            continue

        traits = [t.get("name", "") for t in champion.get("traits", []) if isinstance(t, dict)]
        stats = champion.get("stats", {}) if isinstance(champion.get("stats", {}), dict) else {}

        mapped.append(
            {
                "name": champion.get("name", ""),
                "cost": cost,
                "traits": traits,
                "base_hp": int(stats.get("hp", 600) or 600),
                "base_ad": int(stats.get("ad", 50) or 50),
            }
        )

    return mapped


def _estimate_base_stats(cost: int, role: str) -> Dict[str, int]:
    role_l = (role or "").lower()
    hp_base = {1: 650, 2: 760, 3: 860, 4: 980, 5: 1120}.get(cost, 800)
    ad_base = {1: 45, 2: 55, 3: 65, 4: 75, 5: 85}.get(cost, 60)

    if "tank" in role_l:
        hp_base += 220
        ad_base -= 8
    elif "fighter" in role_l:
        hp_base += 120
        ad_base += 6
    elif "assassin" in role_l:
        hp_base -= 80
        ad_base += 14
    elif "marksman" in role_l:
        ad_base += 10
    elif "caster" in role_l:
        ad_base -= 5
    elif "specialist" in role_l:
        ad_base += 4

    return {"base_hp": max(500, hp_base), "base_ad": max(20, ad_base)}


def _load_champion_catalog_from_set17_markdown(path: Optional[str] = None) -> List[Dict]:
    """Load champions from set17_data.md table as primary full dataset."""
    md_path = path or os.getenv("TFT_SET17_DATA_PATH") or DEFAULT_SET17_MD_PATH
    if not os.path.exists(md_path):
        return []

    try:
        with open(md_path, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception:
        return []

    lines = content.splitlines()
    champs: List[Dict] = []
    in_table = False
    for line in lines:
        s = line.strip()
        if s.startswith("| Name | Cost | Role | Range | Traits | Ability | Mana |"):
            in_table = True
            continue
        if in_table and s.startswith("---"):
            continue
        if in_table and not s.startswith("|"):
            break
        if not in_table or not s.startswith("|"):
            continue

        parts = [p.strip() for p in s.strip("|").split("|")]
        if len(parts) < 7:
            continue
        if parts[0].lower() == "name":
            continue

        name = parts[0]
        try:
            cost = int(parts[1])
        except Exception:
            continue
        if cost not in UNIT_BAG_RULES:
            continue

        role = parts[2]
        traits = [t.strip() for t in parts[4].split(",") if t.strip()]
        ability = parts[5]
        mana = parts[6]
        stats = _estimate_base_stats(cost, role)
        champs.append(
            {
                "name": name,
                "cost": cost,
                "traits": traits,
                "base_hp": stats["base_hp"],
                "base_ad": stats["base_ad"],
                "role": role,
                "ability_name": ability,
                "mana": mana,
            }
        )

    return champs


def generate_unit_pool() -> List[Dict]:
    """生成 TFT 棋子总卡池，每张棋子带独立 uuid。"""
    pool: List[Dict] = []
    champion_catalog = _load_champion_catalog_from_set17_markdown()
    if not champion_catalog:
        champion_catalog = _load_champion_catalog_from_json()
    if not champion_catalog:
        champion_catalog = CHAMPION_CATALOG

    for champion in champion_catalog:
        copies = UNIT_BAG_RULES[champion["cost"]]
        for _ in range(copies):
            pool.append(
                {
                    "uuid": str(uuid.uuid4())[:8],
                    "name": champion["name"],
                    "type": "unit",
                    "cost": champion["cost"],
                    "traits": champion["traits"],
                    "base_hp": champion["base_hp"],
                    "base_ad": champion["base_ad"],
                    "role": champion.get("role", ""),
                    "ability_name": champion.get("ability_name", ""),
                    "mana": champion.get("mana", ""),
                    "star": 1,
                }
            )
    random.shuffle(pool)
    return pool


def roll_shop(level: int, unit_pool: List[Dict], slots: Optional[int] = None) -> List[Dict]:
    """按人口等级从卡池中抽取商店。这里只读卡池，不移除实体，适合 Demo。"""
    slots = slots or SHOP_CONFIG["slots"]
    by_cost: Dict[int, List[Dict]] = {i: [] for i in range(1, 6)}
    for unit in unit_pool:
        by_cost[unit["cost"]].append(unit)

    shop_units: List[Dict] = []
    for _ in range(slots):
        target_cost = _weighted_cost_roll(level)
        bucket = by_cost.get(target_cost) or []
        if not bucket:
            fallback = [u for u in unit_pool if u["cost"] <= target_cost]
            if not fallback:
                fallback = unit_pool
            if not fallback:
                break
            shop_units.append(random.choice(fallback))
            continue
        shop_units.append(random.choice(bucket))
    return shop_units

ROLES_SETUP = AGENT_STYLES[:5]


def generate_deck() -> List[Dict]:
    """返回 TFT 棋子卡池。"""
    return generate_unit_pool()