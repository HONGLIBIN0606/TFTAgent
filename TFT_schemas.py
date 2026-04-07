# -*- coding: utf-8 -*-
"""TFTAgent 结构化输出契约。"""
from pydantic import BaseModel, Field
from typing import Optional, List, Literal


class ActionModel(BaseModel):
    """每回合决策输出。"""
    action_type: Literal["economy", "shop", "board", "end_phase"] = Field(
        default="economy",
        description="当前回合主动作类型。"
    )

    economy_action: Literal["save", "refresh_shop", "buy_xp", "none"] = Field(
        default="none",
        description="经济动作：存钱、刷新、买经验或无操作。"
    )
    streak_plan: Literal["auto", "win_streak", "lose_streak"] = Field(
        default="auto",
        description="本回合节奏目标：走连胜、走连败或自动判断。"
    )
    xp_buy_times: int = Field(default=0, ge=0, le=4, description="本回合买经验次数（用于决定何时升级）。")
    reroll_times: int = Field(default=0, ge=0, le=5, description="追加刷新次数。")

    buy_unit_uuids: List[str] = Field(default_factory=list, description="准备购买的商店棋子 uuid。")
    sell_unit_uuids: List[str] = Field(default_factory=list, description="准备出售的棋子 uuid（可来自备战区或上场区）。")

    board_plan: List[str] = Field(
        default_factory=list,
        description="上阵计划，可使用 unit_uuid->slot 的简洁格式。"
    )

    reasoning: str = Field(default="稳健运营", description="一句话解释回合意图。")


class IdentityInference(BaseModel):
    """单个对手局势推演（TFT）"""
    player_name: str = Field(description="被推测的玩家姓名")
    suspected_comp: str = Field(description="你推测对手主玩阵容/羁绊方向。")
    power_score: int = Field(description="对手战力评分(1-100)", ge=1, le=100)
    reasoning: str = Field(description="基于星级、质量、连胜连败给出推断依据。")


class ReflectionModel(BaseModel):
    """回合结束时的全局反思模型（TFT）"""
    inferences: List[IdentityInference] = Field(
        description="对场上其他存活玩家的阵容与战力推演列表。"
    )
    econ_review: str = Field(description="本回合经济复盘：是否该贪利息、提人口或 D 牌。")
    board_review: str = Field(description="本回合棋盘复盘：前排坦度、后排输出、站位漏洞。")
    next_round_strategy: str = Field(
        description="下一回合核心策略：如提人口、搜关键二星、转阵容。"
    )


class SimpleTraitModel(BaseModel):
    """极简的玩家运营风格模型（TFT）"""
    style_name: str = Field(description="风格标签（如：贪经济、强运营、连胜压制、赌狗）。")
    action_rule: str = Field(description="一句具体运营习惯，例如：'50 金以上才 D 牌，8 级再启动搜四费主 C'。")