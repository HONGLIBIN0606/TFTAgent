# -*- coding: utf-8 -*-
"""Lightweight local RAG for TFT champions and items."""

import json
import os
import re
from collections import Counter
from typing import Dict, List, Optional


def _tokenize(text: str) -> List[str]:
    base_tokens = re.findall(r"[a-z0-9\-\.]+|[\u4e00-\u9fff]{1,}", text.lower())
    tokens = set(base_tokens)
    for tk in base_tokens:
        if re.fullmatch(r"[\u4e00-\u9fff]{2,}", tk):
            for i in range(len(tk) - 1):
                tokens.add(tk[i : i + 2])
    return list(tokens)


def _score_tokens(query: str, record_tokens: List[str]) -> float:
    q = query.lower().strip()
    if not q:
        return 0.0
    q_tokens = _tokenize(q)
    r_tokens = set(record_tokens)
    return sum(1.0 for tk in q_tokens if tk in r_tokens)


class TFTChampionRAG:
    """Champion retriever over champions.json."""

    def __init__(self, champions_json_path: Optional[str] = None):
        base_dir = os.path.dirname(__file__)
        default_path = os.path.normpath(
            os.path.join(base_dir, "..", "simulator", "data", "generated", "champions.json")
        )
        self.champions_json_path = champions_json_path or default_path
        self._records: List[Dict] = []
        self._loaded = False

    def load(self) -> bool:
        if self._loaded:
            return True
        if not os.path.exists(self.champions_json_path):
            return False
        with open(self.champions_json_path, "r", encoding="utf-8") as f:
            champions = json.load(f)
        self._records = [self._to_record(c) for c in champions]
        self._loaded = True
        return True

    def _to_record(self, champion: Dict) -> Dict:
        traits = [t.get("name", "") for t in champion.get("traits", [])]
        role_name = champion.get("role", {}).get("name", "")
        stats = champion.get("stats", {})
        ability = champion.get("ability", {})

        text_lines = [
            f"英雄: {champion.get('name', '')} ({champion.get('shortName', '')})",
            f"费用: {champion.get('cost', '')}",
            f"定位: {role_name}",
            f"羁绊: {', '.join(traits)}",
            f"基础属性: HP {stats.get('hp')}, AD {stats.get('ad')}, AS {stats.get('as')}, 护甲 {stats.get('armor')}, 魔抗 {stats.get('mr')}, 射程 {stats.get('range')}, 法力 {stats.get('manaStart')}/{stats.get('manaMax')}",
            f"技能名: {ability.get('name', '')}",
            f"技能描述: {ability.get('descriptionRaw', '')}",
        ]
        blob = "\n".join(text_lines).lower()
        return {
            "id": champion.get("id", ""),
            "name": champion.get("name", ""),
            "short_name": champion.get("shortName", ""),
            "cost": champion.get("cost", 0),
            "role": role_name,
            "traits": traits,
            "tokens": _tokenize(blob),
            "formatted": "\n".join(text_lines),
        }

    def _score(self, query: str, rec: Dict) -> float:
        score = _score_tokens(query, rec["tokens"])
        q = query.lower()
        if rec["name"].lower() in q:
            score += 5.0
        if rec["short_name"].lower() in q:
            score += 4.0
        for trait in rec["traits"]:
            if trait.lower() in q:
                score += 2.5
        if f"{rec['cost']}费" in q:
            score += 2.0
        return score

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        if not self.load():
            return []
        scored = []
        for rec in self._records:
            s = self._score(query, rec)
            if s > 0:
                scored.append((s, rec))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [r for _, r in scored[:top_k]]

    def format_context(self, results: List[Dict], max_chars: int = 3200) -> str:
        if not results:
            return "未检索到匹配英雄数据。"
        blocks = []
        total = 0
        for i, rec in enumerate(results, start=1):
            block = f"[英雄候选{i}]\n{rec['formatted']}"
            if total + len(block) > max_chars:
                break
            blocks.append(block)
            total += len(block)
        return "\n\n".join(blocks)

    def get_rag_context(self, query: str, top_k: int = 5) -> str:
        return self.format_context(self.retrieve(query=query, top_k=top_k))


class TFTItemRAG:
    """Item retriever + composition helper over items.json."""

    def __init__(self, items_json_path: Optional[str] = None):
        base_dir = os.path.dirname(__file__)
        # Prefer project-local items.json, then legacy simulator path.
        self._path_candidates = [
            items_json_path,
            os.getenv("TFT_ITEMS_PATH"),
            os.path.normpath(os.path.join(base_dir, "items.json")),
            os.path.normpath(os.path.join(base_dir, "..", "simulator", "data", "generated", "items.json")),
        ]
        self.items_json_path = ""
        self._records: List[Dict] = []
        self._loaded = False

    def _resolve_items_path(self) -> Optional[str]:
        for path in self._path_candidates:
            if path and os.path.exists(path):
                return path
        return None

    def load(self) -> bool:
        if self._loaded:
            return True
        resolved = self._resolve_items_path()
        if not resolved:
            return False
        self.items_json_path = resolved
        with open(self.items_json_path, "r", encoding="utf-8") as f:
            items = json.load(f)
        self._records = [self._to_record(i) for i in items]
        self._loaded = True
        return True

    def _to_record(self, item: Dict) -> Dict:
        composition = [c.get("name", "") for c in item.get("composition", [])]
        effects = item.get("effects", {})
        tags = item.get("tags", [])
        text_lines = [
            f"装备: {item.get('name', '')} ({item.get('rawName', '')})",
            f"配方: {' + '.join(composition) if composition else '无'}",
            f"效果键: {', '.join(effects.keys()) if effects else '无'}",
            f"描述: {item.get('descRaw', '')}",
            f"标签: {', '.join(tags) if tags else '无'}",
        ]
        blob = "\n".join(text_lines).lower()
        return {
            "api_name": item.get("apiName", ""),
            "name": item.get("name", ""),
            "raw_name": item.get("rawName", ""),
            "composition": composition,
            "effects": effects,
            "desc_raw": item.get("descRaw", ""),
            "tags": tags,
            "tokens": _tokenize(blob),
            "formatted": "\n".join(text_lines),
        }

    def _match_item(self, name_or_api: str) -> Optional[Dict]:
        if not self.load():
            return None
        q = (name_or_api or "").lower().strip()
        for rec in self._records:
            if rec["name"].lower() == q or rec["raw_name"].lower() == q or rec["api_name"].lower() == q:
                return rec
        for rec in self._records:
            if q in rec["name"].lower() or q in rec["raw_name"].lower() or q in rec["api_name"].lower():
                return rec
        return None

    def _score(self, query: str, rec: Dict) -> float:
        score = _score_tokens(query, rec["tokens"])
        q = query.lower()
        if rec["name"].lower() in q:
            score += 5.0
        if rec["raw_name"].lower() in q:
            score += 3.0
        for comp in rec["composition"]:
            if comp.lower() in q:
                score += 2.0
        return score

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        if not self.load():
            return []
        scored = []
        for rec in self._records:
            s = self._score(query, rec)
            if s > 0:
                scored.append((s, rec))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [r for _, r in scored[:top_k]]

    def get_composition(self, item_name_or_api: str) -> List[str]:
        """Return 2-component recipe names for a target item."""
        rec = self._match_item(item_name_or_api)
        if not rec:
            return []
        return rec["composition"]

    def find_item_by_components(self, component_a: str, component_b: str) -> Optional[Dict]:
        """Find result item by exact two-component recipe (unordered)."""
        if not self.load():
            return None
        target = Counter([component_a, component_b])
        for rec in self._records:
            if Counter(rec["composition"]) == target:
                return rec
        return None

    def suggest_items_from_components(self, components: List[str], top_k: int = 6) -> List[Dict]:
        """Suggest candidate items that can be partially/fully built from given components."""
        if not self.load() or not components:
            return []
        bag = Counter(components)
        scored = []
        for rec in self._records:
            recipe = Counter(rec["composition"])
            if not recipe:
                continue
            matched = sum(min(bag[k], v) for k, v in recipe.items())
            if matched <= 0:
                continue
            # Prefer fully craftable item, then partial match.
            score = 10.0 if matched == sum(recipe.values()) else float(matched)
            scored.append((score, rec))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [r for _, r in scored[:top_k]]

    def craftable_from_inventory(self, components: List[str]) -> List[Dict]:
        """Return all currently craftable items from inventory components (exact pairable)."""
        if not self.load() or not components:
            return []
        bag = Counter(components)
        craftable = []
        for rec in self._records:
            recipe = Counter(rec["composition"])
            if recipe and all(bag[k] >= v for k, v in recipe.items()):
                craftable.append(rec)
        return craftable

    def get_base_components(self) -> List[str]:
        """Return deduplicated component names from all item recipes."""
        if not self.load():
            return []
        parts = set()
        for rec in self._records:
            for c in rec.get("composition", []):
                if c:
                    parts.add(c)
        return sorted(parts)

    def craft_one_from_inventory(self, components: List[str], prefer_item: Optional[str] = None) -> Optional[Dict]:
        """Craft one item from components in-place. Returns crafted item record or None."""
        if not self.load() or not components:
            return None

        bag = Counter(components)
        candidates = self.craftable_from_inventory(components)
        if not candidates:
            return None

        chosen = None
        if prefer_item:
            q = prefer_item.lower().strip()
            for rec in candidates:
                if rec["name"].lower() == q or rec["raw_name"].lower() == q or rec["api_name"].lower() == q:
                    chosen = rec
                    break
        if not chosen:
            chosen = sorted(candidates, key=lambda x: x.get("name", ""))[0]

        recipe = Counter(chosen.get("composition", []))
        if not recipe or not all(bag[k] >= v for k, v in recipe.items()):
            return None

        for k, v in recipe.items():
            bag[k] -= v

        components.clear()
        for k, v in bag.items():
            if v > 0:
                components.extend([k] * v)
        return chosen

    def format_context(self, results: List[Dict], max_chars: int = 2600) -> str:
        if not results:
            return "未检索到匹配装备数据。"
        blocks = []
        total = 0
        for i, rec in enumerate(results, start=1):
            block = f"[装备候选{i}]\n{rec['formatted']}"
            if total + len(block) > max_chars:
                break
            blocks.append(block)
            total += len(block)
        return "\n\n".join(blocks)

    def get_rag_context(self, query: str, top_k: int = 5) -> str:
        return self.format_context(self.retrieve(query=query, top_k=top_k))

    def get_composition_advice(self, components: List[str], top_k: int = 6) -> str:
        """Tool-style helper text for agent prompt injection."""
        if not self.load():
            return "未加载到 items.json，当前无法提供装备合成建议。"

        craftable = self.craftable_from_inventory(components)
        partial = self.suggest_items_from_components(components, top_k=top_k)

        lines = [f"当前散件: {', '.join(components) if components else '无'}"]
        if craftable:
            lines.append("可直接合成:")
            for rec in craftable[:top_k]:
                lines.append(f"- {rec['name']} = {' + '.join(rec['composition'])}")
        else:
            lines.append("当前没有可直接合成的完整两件套。")

        if partial:
            lines.append("相关候选:")
            for rec in partial[:top_k]:
                lines.append(f"- {rec['name']} (配方: {' + '.join(rec['composition'])})")

        return "\n".join(lines)
