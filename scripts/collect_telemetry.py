"""
Run held-out evaluation rollouts and log strongly-typed telemetry to DuckDB.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / 'jackdaw-balatro'))

from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter
from sb3_contrib import MaskablePPO
from itertools import product

from src.telemetry import (
    DEFAULT_DB_PATH,
    TelemetryRewardRecorder,
    format_card_view,
    format_stake,
    init_db,
    load_model_run_config,
    parse_decks_arg,
    parse_stakes_arg,
    set_next_episode_config,
    utc_now,
    write_run_to_duckdb
)





def ppo_action_with_diagnostics(
        model: MaskablePPO,
        obs: dict[str, np.ndarray],
        mask: np.ndarray,
        deterministic: bool,
) -> tuple[int, float | None, float | None]:
    """
    Select an action and extract exact masked action probability and entropy.
    """
    action, _ = model.predict(obs, action_masks = mask, deterministic = deterministic)
    action_int = int(action)

    try:
        with torch.no_grad():
            obs_tensor, _ = model.policy.obs_to_tensor(obs)
            dist = model.policy.get_distribution(obs_tensor, action_masks = mask[None, :])
            entropy = float(dist.entropy().item())
            act_tensor = torch.tensor([action_int], device = model.device)
            prob = float(torch.exp(dist.log_prob(act_tensor)).item())
        return action_int, prob, entropy
    except Exception:
        return action_int, None, None





def resolve_decks_and_stakes(
        cli_decks: list[str] | None,
        cli_stakes: list[str] | None,
        model_path: str,
) -> tuple[list[str], list[int], str]:
    """
    Resolve decks/stake pools via CLI > model run_config.json > default (b_red, White).
    """
    cfg = load_model_run_config(model_path)

    if cli_decks is not None:
        decks = parse_decks_arg(cli_decks)
        deck_src = 'CLI'
    elif cfg.get('back_keys'):
        decks = list(cfg['back_keys'])
        deck_src = 'run_config.json'
    else:
        decks = ['b_red']
        deck_src = 'default'

    if cli_stakes is not None:
        stakes = parse_stakes_arg(cli_stakes)
        stake_src = 'CLI'
    elif cfg.get('stakes'):
        stakes = [int(s) for s in cfg['stakes']]
        stake_src = 'run_config.json'
    else:
        stakes = [1]
        stake_src = 'default'

    return decks, stakes, f"decks = {deck_src}, stakes = {stake_src}"





def main() -> None:
    parser = argparse.ArgumentParser(description = 'Collect Balatro RL telemetry into DuckDB.')
    parser.add_argument('--run-id', required = True, help = 'Unique label (e.g. random_baseline, run_01_baseline_100k_det)')
    parser.add_argument('--policy', choices = ['random', 'ppo'], required = True)
    parser.add_argument('--model', type = str, default = '', help = 'Path to MaskablePPO .zip checkpoint.')
    parser.add_argujment(
        '--decks',
        nargs = '+',
        default = None,
        help = 'Deck back key(s), e.g. b_red b_blue, or \'all\'. Defaults to model run_config.json or Jackdaw default.'
    )
    parser.add_argument(
        '--stakes',
        nargs = '+',
        default = None,
        help = "Stake(s) as 1-8 or names (white, red, ..., gold), or 'all'. Default to model run_config.json or Jackdaw default."
    )
    parser.add_argument('--episodes', type = int, default = 200, help = 'Number of held-out evaluation games.')
    parser.add_argument('--base-seed', type = int, default = 10_000, help = 'Starting integer seed for deterministic eval.')
    parser.add_argument('--deterministic', action = 'store_true', help = 'Use argmax policy actions (PPO only).')
    parser.add_argument('--overwrite', action = 'store_true', help = 'Replace existing rows for this run-id.')
    parser.add_argument('--notes', type = str, default = '')
    args = parser.parse_args()

    model: MaskablePPO | None = None
    if args.policy == 'ppo': 
        if not args.model:
            raise ValueError('--model is required when --policy ppo')
        model = MaskablePPO.load(args.model, device = 'cpu')

    back_keys, stakes, source_desc = resolve_decks_and_stakes(args.decks, args.stakes, args.model)
    schedule = list(product(back_keys, stakes))

    recorder = TelemetryRewardRecorder()
    env = BalatroGymnasiumEnv(
        adapter_factory = DirectAdapter,
        back_keys = back_keys,
        stakes = stakes,
        reward_fn = recorder,
        max_free_moves = 10,
    )

    
    print(
        f"[{args.run_id}] Config ({source_desc}) -> "
        f"decks = {back_keys}, stakes = {[format_stake(s) for s in stakes]}"
        f"({len(schedule)} combo(s), round-robin across {args.episodes} episodes)"
    )

    rng = np.random.default_rng(args.base_seed)
    all_episodes: list[dict] = []
    all_steps: list[dict] = []
    t0 = time.perf_counter()

    for ep_idx in range(args.episodes):
        ep_seed = args.base_seed + ep_idx
        ep_deck, ep_stake = schedule[ep_idx % len(schedule)]

        # Deterministically set the exact (deck, stake) before resetting Rust GymEnv
        set_next_episode_config(env, deck = ep_deck, stake = ep_stake)
        obs, info = env.reset(seed = ep_seed)

        recorder.set_episode_metadata(deck = ep_deck, stake = ep_stake)
        done = False
        final_info = info

        while not done:
            mask = env.action_masks()
            legal_indices = np.flatnonzero(mask)
            legal_count = int(len(legal_indices))

            if args.polciy == 'random':
                action = int(rng.choice(legal_indices))
                prob = 1 / legal_count if legal_count > 0 else None
                entropy = float(np.log(legal_count)) if legal_count > 0 else 0.0
            else:
                assert model is not None
                action, prob, entropy = ppo_action_with_diagnostics(
                    model, obs, mask, deterministic = args.deterministic
                )

            hand_before: list[str] | None = None
            if action < len(env._action_table):
                chosen_fa = env._action_table[action]
                if getattr(chosen_fa, 'card_target', None):
                    hand_before = [format_card_view(c) for c in env.game.hand]

            recorder.set_step_context(
                run_id = args.run_id,
                episode_id = ep_idx,
                discrete_action_id = action,
                legal_actions_count = legal_count,
                action_prob = prob,
                polciy_entropy = entropy,
                hand_before = hand_before,
            )

            obs, _reward, terminated, truncated, final_info = env.step(action)
            done = bool(terminated or truncated)

        ep_summary = recorder.summarize_episode(
            run_id = args.run_id,
            episode_id = ep_idx,
            seed = str(ep_seed),
            final_info = final_info,
            deck = ep_deck,
            stake = ep_stake,
        )

        all_episodes.append(ep_summary)
        all_steps.extend(recorder.current_steps)

    env.close()
    elapsed = time.perf_counter() - t0

    # Derive the actual decks and stakes observed in this run for run-level metadata
    observed_decks = sorted({e['deck'] for e in all_episodes})
    observed_stakes = sorted({int(e['stake']) for e in all_episodes})

    con = init_db(DEFAULT_DB_PATH)
    run_meta = {
        'run_id': args.run_id,
        'created_at': utc_now(),
        'policy_type': args.policy,
        'model_path':args.model,
        'num_episodes': args.episodes,
        'deck_json': json.dumps(observed_decks),
        'stake_json': json.dumps(observed_stakes),
        'deterministic': bool(args.deterministic),
        'base_seed': args.base_seed,
        'notes': args.notes,
    }

    write_run_to_duckdb(
        con,
        run_meta = run_meta,
        episodes = all_episodes,
        steps = all_steps,
        overwrite = args.overwrite,
    )
    con.close()

    rounds = np.mean([e['rounds_beaten'] for e in all_episodes])
    antes = np.mean([e['ante_reached'] for e in all_episodes])
    wins = np.mean([e['won'] for e in all_episodes]) * 100
    reasons = dict(Counter(e['end_reason'] for e in all_episodes))
    print(
        f"[{args.run_id}] Logged {len(all_episodes)} episodes ({len(all_steps):,} steps)"
        f"in {elapsed:.1f}s -> {DEFAULT_DB_PATH}"
    )

    print(f"Mean Ante: {antes:3.f} | Mean Rounds Beaten: {rounds:.3f} | Win Rate: {wins:.2f}%")
    if len(observed_decks) > 1 or len(observed_stakes) > 1:
        grouped = (
            ep_df.groupby(['deck', 'stake'], as_index = False)
            .agg(
                episodes = ('episode_id', 'count'),
                mean_ante = ('ante_reached', 'mean'),
                mean_rounds = ('rounds_beaten', 'mean'),
                win_pct = ('won', lambda s: s.mean() * 100.0),
            ).sort_values(['deck', 'stake'])
        )
        for row in grouped.itertuples():
            print(
                f" {row.deck} / {format_stake(row.stake)} (n = {row.episodes}): "
                f"Ante-{row.mean_ante:.3f} | Rounds {row.mean_rounds:.3f} | Win {row.win_pct:.2f}%"
            )
    print(f"End reasons: {dict(Counter(ep_df['end_reason']))}")





if __name__ == '__main__':
    main()