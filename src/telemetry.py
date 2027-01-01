"""
DuckDB telemetry schema and step recorder for Jackdaw Balatro.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from collections import Counter

import duckdb
import numpy as np
import pandas as pd
from jackdaw.engine.actions import GamePhase
from jackdaw.env.action_space import ACTION_VERSION, FREE_ACTION_TYPES, ActionType
from jackdaw.env.rewards import RewardFn, ShapedReward, Transition

DEFAULT_DB_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "telemetry"
    / "balatro_telemetry.duckdb"
)

ALL_DECKS: list[str] = [
    'b_red',
    'b_blue',
    'b_yellow',
    'b_green',
    'b_magic',
    'b_nebula',
    'b_ghost',
    'b_abandoned',
    'b_checkered',
    'b_zodiac',
    'b_painted',
    'b_anaglyph',
    'b_plasma',
    'b_erratic',
]

STAKE_NAMES: dict[int, str] = {
    1: 'White',
    2: 'Red',
    3: 'Green',
    4: 'Black',
    5: 'Blue',
    6: 'Purple',
    7: 'Orange',
    8: 'Gold'
}

ALL_STAKES: list[int] = list(STAKE_NAMES.keys())
STAKE_NAME_TO_ID: dict[str, int] = {name.lower(): sid for sid, name in STAKE_NAMES.items()}





def format_stake(stake: int | None) -> str:
    if stake is None or stake <= 0:
        return 'Unknown'
    name = STAKE_NAMES.get(int(stake), f'Stake {stake}')

    return f'{int(stake)} ({name})'





def parse_decks_args(values: list[str] | None) -> list[str] | None:
    """
    Parse CLI --decks values ('b_red', 'b_blue', or 'all')
    """
    if not values:
        return ['b_red']

    cleaned = [v.strip() for v in values if v.strip()]
    if any(v.lower() == 'all' for v in cleaned):
        return list(ALL_DECKS)

    return cleaned





def parse_stakes_args(values: list[str] | None) -> list[int] | None:
    """
    Parse CLI --stakes values (ints 1-8 or names like 'white', 'gold' or 'all').
    """
    if not values:
        return [1]
    cleaned = [v.strip().lower() for v in values if v.strip()]
    if 'all' in cleaned:
        return list(ALL_STAKES)
    parsed: list[int] = []
    for token in cleaned:
        if token.isdigit():
            sid = int(token)
            if sid not in STAKE_NAMES:
                raise ValueError(f"Stake must be 1-8, got {sid}")
            parsed.append(sid)
        elif token in STAKE_NAME_TO_ID:
            parsed.append(STAKE_NAME_TO_ID[token])
        else:
            valid = ', '.join(STAKE_NAME_TO_ID.keys())
            raise ValueError(f"Unknown stake {token!r}. Use 1-8, 'all', or one of: {valid}")

    return parsed





def load_model_run_config(model_path: str) -> dict[str, Any]:
    """
    Auto-load run_config.json saved alongside a model checkpoint, if present.
    """
    if not model_path:
        return {}
    cfg_path = Path(model_path).resolve().parent / 'run_config.json'
    if not cfg_path.exists():
        return {}
    try: 
        return json.loads(cfg_path.read_text(encoding = 'utf-8'))
    except Exception:
        return {}





def set_next_episode_config(env: Any, *, deck: str, stake: int) -> None:
    """
    Pin the exact (deck, stake) that BalatroGymnaisumEnv will instantiate on the next reset().
    """
    starts = getattr(env, '_starts', None)
    if starts is None:
        inner = getattr(env, '_inner', None)
        starts = getattr(inner, '_starts', None)
    if starts is None:
        raise AttributeError("Could not locate EpisodeStarts on env to set deck/stake.")
    starts.back_keys = [deck]
    starts.stakes = [int(stake)]





def extract_deck_and_stake(
        game: Any,
        fallback_decks: list[str] | None = None,
        fallback_stakes: list[int] | None = None,
) -> tuple[str, int]:
    """
    Fallback inspector via Game.to_dict() when deck/stake aren't explicityly scheduled.
    """
    deck: str | None = None
    stake: int | None = None

    if game is not None and hasattr(game, 'to_dict'):
        try:
            state = game.to_dict()
            if isinstance(state, dict):
                for key in ('back_key', 'back', 'selected_back'):
                    val = state.get(key)
                    if isinstance(val, str) and val:
                        deck = val
                        break
                    if isinstance(val, dict):
                        sub = val.get('key') or val.get('name')
                        if isinstance(sub, str) and sub:
                            deck = sub
                            break

                raw_stake = state.get('stake')
                if isinstance(raw_stake, (int, np.integer)):
                    stake = int(raw_stake)
                elif isinstance(raw_stake, str) and raw_stake.lower() in STAKE_NAME_TO_ID:
                    stake = STAKE_NAME_TO_ID[raw_stake.lower()]
        except Exception:
            pass

    if deck is None:
        deck = fallback_decks[0] if fallback_decks and len(fallback_decks) == 1 else 'unknown'
    if stake is None:
        stake = int(fallback_stakes[0]) if fallback_stakes and len(fallback_stakes) == 1 else 0

    return deck, stake





def init_db(db_path: Path = DEFAULT_DB_PATH) -> duckdb.DuckDBPyConnection:
    """
    Create the DuckDB database and strongly-typed telemetry tables.
    """
    db_path.parent.mkdir(parents = True, exist_ok = True)
    con = duckdb.connect(str(db_path))

    con.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            run_id VARCHAR PRIMARY KEY,
            created_at TIMESTAMP,
            policy_type VARCHAR,
            model_path VARCHAR,
            action_version INTEGER,
            num_episodes INTEGER,
            deck_json VARCHAR,
            stake_json INTEGER,
            deterministic BOOLEAN,
            seed_prefix VARCHAR,
            notes VARCHAR
            );
    """)

    con.execute("""
        CREATE TABLE IF NOT EXISTS episodes (
            run_id VARCHAR,
            episode_id INTEGER,
            seed VARCHAR,
            ante_reached INTEGER,
            rounds_beaten INTEGER,
            bosses_beaten INTEGER,
            won BOOLEAN,
            total_steps INTEGER,
            total_reward DOUBLE,
            final_dollars INTEGER,
            peak_dollars INTEGER,
            hands_played INTEGER,
            discards_used INTEGER,
            blinds_skipped INTEGER,
            cards_bought INTEGER,
            buy_and_uses INTEGER,
            vouchers_redemeed INTEGER,
            boosters_opened INTEGER,
            pack_cards_picked INTEGER,
            packs_skipped INTEGER,
            shop_rerolls INTEGER,
            jokers_sold INTEGER,
            consumables_used INTEGER,
            free_moves_used INTEGER,
            death_phase VARCHAR,
            death_blind VARCHAR,
            death_chips DOUBLE,
            death_target_chips DOUBLE,
            death_chip_ratio DOUBLE,
            final_joker_count INTEGER,
            final_jokers_json VARCHAR,
            top_poker_hand VARCHAR
        );
    """)

    con.execute("""
        CREATE TABLE IF NOT EXISTS steps (
            run_id VARCHAR,
            episode_id INTEGER,
            step_idx INTEGER,
            phase_before VARCHAR,
            phases_after VARCHAR,
            ante INTEGER,
            round INTEGER,
            blind_on_deck VARCHAR,
            discrete_action_id INTEGER,
            action_type_id INTEGER,
            action_type VARCHAR,
            is_free_move BOOLEN,
            entity_target INTEGER,
            num_cards_selected INTEGER,
            action_repr VARCHAR,
            legal_actions_count INTEGER,
            action_prob DOUBLE,
            policy_entropy DOUBLE,
            chips_scored DOUBLE,
            chips_after DOUBLE,
            blind_chips DOUBLE,
            dollars_before INTEGER,
            dollars_after INTEGER,
            hands_left INTEGER,
            discards_left INTEGER,
            joker_count INTEGER,
            reward DOUBLE,
            blind_beaten BOOLEAN,
            boss_beaten BOOLEAN,
            run_won BOOlEAN,
            terminated BOOLEAN,
            truncated BOOLEAN,
            selected_cards VARCHAR,
            hand_before_json VARCHAR,
            poker_hand VARCHAR,
            score_chips DOUBLE,
            score_mult DOUBLE,
            score_debuffed BOOLEAN,
        );
    """)

    return con






def _enum_name(val: Any) -> str:
    if isinstance(val, GamePhase):
        return val.name
    return val.name if hasattr(val, 'name') else ("" if val is None else str(val))





def _finite_float(val: Any) -> float:
    f = float(val)
    return f if math.isfinite(f) else 0.0





def _extract_card_selection(card_target: Any) -> tuple[int | None, str]:
    """
    Extract (count, indices, json_indices) from FactoredAction.card_target
    """
    if card_target is None:
        return None, [], ""

    if isinstance(card_target, np.ndarray):
        indices = (
            np.flatnonzero(card_target).tolist()
            if card_target.dtype == np.bool_
            else [int(x) for x in card_target.tolist()]
        )
        return len(indices), indices, json.dumps(indices)
    if isinstance(card_target, (tuple, list)):
        indices = [int(x) for x in card_target]
        return len(indices), indices, json.dumps(indices)

    return None, [], ""





def format_card_view(card: Any) -> str:
    """
    Format a Jackdaw CardView concisely (e.g. 'C_K' or 'H_A[m_glass, foil, Red]).
    """
    front = getattr(card, 'front', None)
    if not front:
        suit = str(getattr(card, 'suit', '?'))[:1]
        rank = str(getattr(card, 'rank', '?'))
        front = f"{suit}_{rank}"

    mods: list[str] = []
    key = getattr(card, 'key', None)
    if key and key != 'c_base':
        mods.append(str(key))
    edition = getattr(card, 'edition', None)
    if edition:
        mods.append(str(edition))
    seal = getattr(card, 'seal', None)
    if seal:
        mods.append(f"{seal}Seal")
    if getattr(card, 'debuff', False):
        mods.append('debuff')
    if getattr(card, 'face_down', False):
        mods.append('flipped')

    return f"{front}[{','.join(mods)}]" if mods else str(front)





def _extract_joker_keys(game: Any) -> list[str]:
    """
    Extract owned Joker keys from Transition.game (jackdaw.core.Game).
    """
    if game is None:
        return []

    jokers = getattr(game, 'jokers', None)
    if not jokers:
        return []

    names: list[str] = []
    for j in jokers:
        for attr in ('center_key', 'key', 'name', 'id'):
            val = getattr(j, attr, None)
            if val is not None:
                names.append(str(val))
                break
        else:
            names.append(str(j))

    return names










class TelemetryRewardRecorder:
    """
    Wraps any Jackdaw RewardFn to record strongly-typed Transistions.
    """
    def __init__(self, base_reward_fn: RewardFn | None = None):
        self.base_reward_fn: RewardFn = base_reward_fn or ShapedReward()
        self.current_steps: list[dict[str, Any]] = []
        self._ctx: dict[str, Any] = {}
        self._step_idx = 0
        self.last_jokers: list[str] = []
        self.peak_dollars = 0
        self.episode_deck: str | None = None
        self.episode_stake: int | None = NOne



    def reset(self) -> None:
        """
        Called automatically by BalatroGymnasiumEnv on every env.reset().
        """
        if hasattr(self.base_reward_fn, 'reset'):
            self.base_reward_fn.reset()

        self.current_steps = []
        self._ctx = {}
        self._step_idx = 0
        self.last_jokers = []
        self.peak_dollars = 0
        self.episode_deck = None
        self.episode_stake = None



    def set_episode_metatdata(self, *, deck: str, stake: int) -> None:
        self.episode_deck = deck
        self.episode_stake = int(stake)



    def set_step_context(
            self,
            *,
            run_id: str,
            episode_id: int,
            discrete_action_id: int,
            legal_actions_count: int,
            action_prob: float | None = None,
            policy_entropy: float | None = None,
            hand_before: list[str] | None = None,
    ) -> None:
        self._ctx = {
            'run_id': run_id,
            'episode_id': episode_id,
            'discrete_action_id': int(discrete_action_id),
            'legal_actions_count': int(legal_actions_count),
            'action_prob': action_prob,
            'policy_entropy': policy_entropy,
            'hand_before': hand_before,
        }



    def __call__(self, t: Transition) -> float:
        reward = float(self.base_reward_fn(t))

        # Capture deck/stake lazily from Transition.game if not already set
        if self.episode_deck is None or self.episode_stake in (None, 0):
            d, s = extract_deck_and_stake(t.game)
            if self.episode_deck is None and d != 'unknown':
                self.episode_deck = d
            if self.episode_stake in (None, 0) and s != 0:
                self.episode_stake = s

        action_type = ActionType(int(t.action.action_type))
        entity_target = getattr(t.action, 'entity_target', None)
        num_cards, card_indices_json = _extract_card_selection(
            getattr(t.action, 'card_target', None)
        )

        jokers = _extract_joker_keys(t.game)
        self.last_jokers = jokers

        dollars_before = int(t.prev.dollars)
        dollars_after = int(t.curr.dollars)
        self.peak_dollars = max(self.peak_dollars, dollars_before, dollars_after)

        num_cards, card_indices, card_indices_json = _extract_card_selection(
            getattr(t.action, 'card_target', None)
        )

        hand_before: list[str] | None = self._ctx.get('hand_before')
        if hand_before:
            hand_before_json = json.dumps(hand_before)
            selected_cards = ', '.join(
                hand_before[i] for i in card_indices if 0 <= i < len(hand_before)
            )
        else:
            hand_before_json = ''
            selected_cards = ''

        poker_hand: str | None = None
        score_chips: float | None = None
        score_mult: float | None = None
        score_debuffed: bool | None = None
        if action_type == ActionType.PlayHand and t.game is not None:
            ls = getattr(t.game, 'last_score', None)
            if ls is not None:
                poker_hand = str(getattr(ls, 'hand_type', '')) or None
                score_chips = _finite_float(getattr(ls, 'chips', 0.0))
                score_mult = _finite_float(getattr(ls, 'mult', 0.0))
                score_debuffed = getattr(ls, 'debuffed', False)

        self.current_steps.append(
            {
                'run_id': self._ctx.get('run_id', ''),
                'episode_id': self._ctx.get('episode_id', -1),
                'step_idx': self._step_idx,
                'phase_before': _enum_name(t.prev.phase),
                'phase_after': _enum_name(t.curr.phase),
                'ante': int(t.blind_ante),
                'round': int(t.prev.round),
                'blind_on_deck': '' if t.prev.blind_on_deck is None else str(t.prev.blind_on_deck),
                'discrete_action_id': self._ctx.get('discrete_action_id', -1),
                'action_type_id': int(action_type),
                'action_type': action_type.name,
                'is_free_move': action_type in FREE_ACTION_TYPES,
                'entity_target': int(entity_target) if entity_target is not None else None,
                'num_cards_selected': num_cards,
                'card_indices_json': card_indices_json,
                'action_repr': repr(t.action)[:140],
                'legal_actions_count': self._ctx.get('legal_actions_count', 0),
                'action_prob': self._ctx.get('action_prob'),
                'policy_entropy': self._ctx.get('policy_entropy'),
                'chips_scored': _finite_float(t.chips_scored),
                'chips_after': _finite_float(t.curr.chips),
                'blind_chips': _finite_float(t.prev.blind_chips),
                'dollars_before': dollars_before,
                'dollars_after': dollars_after,
                'hands_left': int(t.curr.hands_left),
                'discards_left': int(t.curr.discards_left),
                'joker_count': len(jokers),
                'reward': reward,
                'blind_beaten': bool(t.blind_beaten),
                'boss_beaten': bool(t.boss_beaten),
                'run_won': bool(t.run_won),
                'terminated': bool(t.terminated),
                'truncated': bool(t.truncated),
                'num_cards_selected': num_cards,
                'card_indices_json': card_indices_json,
                'selected_cards': selected_cards,
                'hand_before_json': hand_before_json,
                'poker_hand': poker_hand,
                'score_chips': score_chips,
                'score_mult': score_mult,
                'score_debuffed': score_debuffed,
            }
        )

        self._step_idx += 1

        return reward



    def summarize_episode(
            self,
            *,
            run_id: str,
            episode_id: int,
            seed: str,
            final_info: dict[str, Any],
            deck: str | None = None,
            stake: int | None = None,
    ) -> dict[str, Any]:
        steps = self.current_steps
        last = steps[-1] if steps else {}



        def _count(at: ActionType) -> int:
            return sum(1 for s in steps if s['action_type_id'] == int(at))



        won = bool(final_info.get('balatro/won', any(s['run_won'] for s in steps)))
        if won:
            end_reason, end_detail = 'won', ''
        elif 'balatro/not_ported' in final_info:
            end_reason, end_detail = 'not_ported', str(final_info['balatro/not_ported'])
        elif 'balatro/refused' in final_info:
            end_reason, end_detail = 'refused', str(final_info['balatro/refused'])
        elif last.get('truncated', False):
            end_reason, end_detail = 'max_steps', ''
        else:
            end_reason, end_detail = 'game_over', ''

        death_chips = float(last.get('chips_after', 0.0))
        death_target = float(last.get('blind_chips', 0.0))
        death_ratio = (
            min(death_chips / death_target, 1.0)
            if 0.0 < death_target < math.inf
            else 0.0
        )

        hand_counts = Counter(s['poker_hand'] for s in steps if s.get('poker_hand'))
        top_poker_hand = hand_counts.most_common(1)[0][0] if hand_counts else ''

        return {
            'run_id': run_id,
            'episode_id': episode_id,
            'seed': seed,
            'deck': deck or self.episode_deck or 'unknown',
            'stake': int(stake if stake is not None else (self.episode_stake or 0)),
            'ante_reached': int(final_info.get('balatro/ante_reached', last.get('ante', 1))),
            'rounds_beaten': int(
                final_info.get('balatro/rounds_beaten', sum(1 for s in steps if s['bind_beaten']))
            ),
            'bosses_beaten': sum(1 for s in steps if s['boss_beaten']),
            'won': won,
            'end_reason': end_reason,
            'end_detail': end_detail,
            'total_steps': len(steps),
            'total_reward': float(sum(s['reward'] for s in steps)),
            'final_dollars': int(last.get('dollars_after', 0)),
            'peak_dollars': int(self.peak_dollars),
            'hands_played': _count(ActionType.PlayHand),
            'discards_used': _count(ActionType.Discard),
            'blinds_skipped': _count(ActionType.SkipBlind),
            'cards_bought': _count(ActionType.BuyCard),
            'buy_and_uses': _count(ActionType.BuyAndUse),
            'vouchers_redeemed': _count(ActionType.RedeemVoucher),
            'boosters_opened': _count(ActionType.OpenBooster),
            'pack_cards_picked': _count(ActionType.PickPackCard),
            'packs_skipped': _count(ActionType.SkipPack),
            'shop_rerolls': _count(ActionType.Reroll),
            'jokers_sold': _count(ActionType.SellJoker),
            'consumables_used': _count(ActionType.UseConsumable),
            'free_moves_used': sum(1 for s in steps if s['is_free_move']),
            'death_phase': str(last.get('phase_before', '')),
            'death_blind': str(last.get('blind_on_deck', '')),
            'death_chips': death_chips,
            'death_target_chips': death_target,
            'death_chip_ratio': death_ratio,
            'final_joker_count': len(self.last_jokers),
            'final_jokers_json': json.dumps(self.last_jokers),
            'top_poker_hand': top_poker_hand,
        }





def write_run_to_duckdb(
        con: duckdb.DuckDBPyConnection,
        *,
        run_meta: dict[str, Any],
        episodes: list[dict[str, Any]],
        steps: list[dict[str, Any]],
        overwrite: bool = False,
) -> None:
    """
    Batch-insert run metadata, episodes, and steps into DuckDB by column name.
    """
    run_id = run_meta['run_id']
    if overwrite:
        con.execute("DELETE FROM steps WHERE run_id = ?", [run_id])
        con.execute("DELETE FROM episodes WHERE run_id = ?", [run_id])
        con.execute("DELETE FROM runs WHERE run_id = ?", [run_id])

    run_meta = {**run_meta, 'action_version': int(ACTION_VERSION)}
    run_df = pd.DataFrame([run_meta])
    ep_df = pd.DataFrame(episodes)
    step_df = pd.DataFrame(steps)

    con.register('tmp_run', run_df)
    con.execute('INSERT INTO runs BY NAME SELECT * FROM tmp_run')
    con.unregister('tmp_run')

    if not ep_df.empty:
        con.register('tmp_ep', ep_df)
        con.execute('INSERT INTO episodes BY NAME SELECT * FROM tmp_ep')
        con.unregister('tmp_ep')

    if not step_df.empty:
        con.register('tmp_step', step_df)
        con.execute('INSERT INTO steps BY NAME SELECT * FROM tmp_step')
        con.unregister('tmp_step')




def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo = None)