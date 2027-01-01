"""
Interactice DuckDB + Streamlit analytics dashboard for Balatro RL.
"""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.telemetry import format_stake

DB_PATH = ROOT_DIR / 'data' / 'telemetry' / 'balatro_telemetry.duckdb'
EXP_DIR = ROOT_DIR / 'experiments'

st.set_page_config(page_title = 'Balatro RL Telemetry', layout = 'wide')
st.title('Balatro RL - DuckDB Behavioral and Training Analytics')



@st.cache_resources
def get_connection() -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(DB_PATH), read_only = True)





def build_filters(
        runs: list[str],
        decks: list[str],
        stakes: list[int],
        alias: str = 'e',
) -> tuple[str, list]:
    """
    Build a parameterized SQL WHERE clause for run_id, deck, and stake.
    """
    r_ph = ', '.join(['?'] * len(runs))
    d_ph = ', '.join(['?'] * len(decks))
    s_ph = ', '.join(['?'] * len(stakes))
    clause = f"{alias}.run_id IN ({r_ph}) AND {alias}.deck IN ({d_ph}) AND {alias}.stake IN ({s_ph})"

    return clause, [*runs, *decks, *stakes]





if not DB_PATH.exists():
    st.warning(
        f"No DuckDB database found at {DB_PATH}. \n\n"
        "Run 'scripts/collect_telemetry.py' first to populate evaluation runs."
    )
    st.stop()

con = get_connection()
runs_df = con.execute('SELECT * FROM runs ORDER BY created_at DESC').df()

if runs_df.empty:
    st.info('Database exists but contains no runs yet.')
    st.stop()

selected_runs = st.sidebar.multiselect(
    'Evaluation Runs',
    options = runs_df['run_id'].tolist(),
    default = runs_df['run_id'].tolist()[:4]
)

if not selected_runs:
    st.info('Select at least one run in the sidebar.')
    st.stop()

run_ph = ', '.join(['?'] * len(selected_runs))
available_decks = con.execute(
    f"SELECT DISTINCT deck FROM episodes WHERE run_id IN ({run_ph}) ORDER BY deck",
    selected_runs,
).df()['deck'].tolist()

available_stakes = con.execute(
    f"SELECT DISTINCT stake FROM episodes WHERE run_id IN ({run_ph}) ORDER BY stake",
    selected_runs,
).df()['stake'].tolist()

selected_decks = st.sidebar.multiselect(
    'Decks',
    options = available_decks,
    default = available_decks
)

selected_stakes = st.sidebar.multiselect(
    'Stakes',
    options = available_stakes,
    default = available_stakes,
    format_func = format_stake,
)

if not selected_decks or not selected_stakes:
    st.info('Select at least one deck and one stake in the sidebar.')
    st.stop()

ep_where, ep_params = build_filters(selected_runs, selected_decks, selected_stakes, alias = 'e')

tab_overview, tab_actions, tab_survival, tab_economy, tab_replay = st.tabs(
    [
        '1. Run Comparison',
        '2. Agent Behavior and Actions',
        '3. Survival and Failure Modes',
        '4. Economy and Jokers',
        '5. Episode Replay and Training Logs'
    ]
)





"""
TAB 1. Run Comparison
"""
with tab_overview:
    summary_df = con.execute(
        f"""
        SELECT
            e.run_id,
            e.deck,
            e.stake,
            r.policy_type,
            r.determinisitic,
            COUNT(*) AS episodes,
            ROUND(AVG(e.ante_reached), 3) AS mean_ante,
            ROUND(AVG(e.rounds_beaten), 3) AS mean_rounds_beaten,
            ROUND(100.0 * AVG(CASE WHEN e.rounds_beaten >= 1 THEN 1 ELSE 0 END),
            ROUND(AVG(e.bosses_beaten), 3) AS mean_bosses,
            ROUND(100.0 * AVG(CASE WHEN e.won THEN 1 ELSE 0 END), 2) AS win_rate_pct,
            ROUND(AVG(e.total_reward), 4) AS mean_reward,
            ROUND(AVG(e.total_steps), 1) AS mean_steps,
            ROUND(AVG(e.free_moves_used), 2) AS avg_free_moves,
            ROUND(100.0 * AVG(e.death_chip_ratio), 1) AS avg_death_chip_pct
        FROM episodes e
        JOIN runs r USING (run_id)
        WHERE {ep_where}
        GROUP BY e.run_id, e.deck, e.stake, r.policy_type, r.deterministic
        ORDER BY mean_rounds_beaten DESC
        """,
        ep_params,
    ).df()

    if summary_df.empty:
        st.info('No episodes match the current Run / Deck / Stake filter.')
        st.stop()

    summary_df['stake_label'] = summary_df['stake'].map(format_stake)
    summary_df['run_label'] = (
        summary_df['run_id'] + ' (' + summary_df['deck'] + ' . ' + summary_df['stake_label'] + ')'
    )

    st.subheader('Held-Out Evaluation Summary (By Run, Deck, and Stake)')
    display_cols = [
        'run_id',
        'deck',
        'stake_label',
        'policy_type',
        'determinisitic',
        'episodes',
        'mean_ante',
        'mean_rounds_beaten',
        'beat_r1_pct',
        'mean_bosses',
        'win_rate_pct',
        'mean_reward',
        'mean_steps',
        'avg_free_moves',
        'avg_death_chip_pct',
    ]
    st.dataframe(summary_df[display_cols], use_container_width = True, hide_index = True)

    c1, c2 = st.columns(2)
    with c1:
        fig_rounds = px.bar(
            summary_df,
            x = 'run_label',
            y = 'mean_rounds_beaten',
            color = 'deck',
            text_auto = '.3f',
            title = 'Mean Rounds Beaten per Episode',
        )

        st.plotly_chart(fig_rounds, use_container_width=True)
    with c2:
        fig_chips = px.bar(
            summary_df,
            x = 'run_label',
            y = 'avg_death_chip_pct',
            color = 'stake_label',
            text_auto = '.1f',
            title = 'Mean % of Target Blind Chips Scored Before Death',
        )

        st.plotly_chart(fig_chips, use_container_width=True)





"""
TAB 2: Agent Behavior and Actions
"""
with tab_actions:
    action_df = con.execute(
        f"""
        SELECT
            s.run_id,
            s.phase_before,
            s.action_type,
            s.is_free_move,
            COUNT(*) AS n_steps,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY s.run_id), 2) AS pct_of_run,
            ROUND(AVG(s.num_cards_selected), 2) AS avg_cards_selected,
            ROUND(AVG(s.chips_scored), 1) AS avg_chips_scored,
            ROUND(AVG(s.policy_entropy), 3) AS avg_entropy,
            ROUND(AVG(s.action_prob), 4) AS avg_action_prob,
            ROUND(AVG(s.legal_actions_count), 1) AS avg_legal_actions
        FROM steps s
        JOIN episodes e USING (run_id, episode_id)
        WHERE {ep_where}
        GROUP BY s.run_id, s.phase_before, s.action_type, s.is_free_move
        ORDER BY s.run_id, n_steps DESC
        """,
        ep_params,
    ).df()

    st.subheader('Exact ActionType Distribution (% of Total Steps)')
    fig_act = px.bar(
        action_df,
        x = 'action_type',
        y = 'pct_of_run',
        color = 'run_id',
        barmode = 'group',
        title = 'Action Distribution Across the Jackdaw ActionTypes'
    )

    st.plotly_chart(fig_act, use_container_width = True)
    play_df = con.execute(
        f"""
        SELECT s.run_id, e.deck, e.stake, s.num_cards_selected, s.chips_scored, s.policy_entropy
        FROM steps s
        JOIN episodes e USING (run_id, episode_id)
        WHERE {ep_where} AND s.action_type = 'PlayHand'
        """,
        ep_params,
    ).df()

    if not play_df.empty:
        c1, c2 = st.columns(2)
        with c1:
            fig_score = px.box(
                play_df,
                x = 'run_id',
                y = 'chips_scored',
                points = False,
                title = 'Chips Scored per Played Hand',
            )

            st.plotly_chart(fig_score, use_container_width = True)
        with c2:
            cards_df = (
                play_df.dropna(subset=['num_cards_selected'])
                .groupby(['run_id', 'num_cards_selected'], as_index = False)
                .size()
            )

            cards_df['pct'] = (
                100.0 * cards_df['size'] / cards_df.groupby('run_id')['size'].transform('sum')
            )

            fig_cards = px.bar(
                cards_df,
                x = 'num_cards_selected',
                y = 'pct',
                color = 'run_id',
                barmode = 'group',
                title = 'Cards Played per PlayHand Action (1-5 Cards, %)',
            )

            st.plotly_chart(fig_cards, use_container_width = True)

        fig_ent = px.box(
            play_df.dropna(subset=['policy_entropy']),
            x = 'run_id',
            y = 'policy_entropy',
            points = False,
            title = 'Policy Entropy During PlayHand Decisions',
        )

        st.plotly_chart(fig_ent, use_container_width = True)

    hand_type_df = con.execute(
        f"""
        SELECT
            s.run_id,
            s.poker_hand,
            COUNT(*) AS n_plays,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY s.run_id), 2) AS pct_of_plays,
            ROUND(AVG(s.chips_scored), 2) AS avg_chips_scored,
            ROUND(AVG(s.score_chips), 1) AS avg_base_chips,
            ROUND(AVG(s.score_mult), 2) AS avg_mult
            ROUND(AVG(s.num_cards_selected), 2) AS avg_cards_played,
            ROUND(100.0 * AVG(CASE WHEN s.score_debuffed THEN 1 ELSE 0 END), 1) AS debuffed_pct
        FROM steps s
        JOIN episodes e USING (run_id, episode_id)
        WHERE {ep_where} AND s.action_type = 'PlayHand' AND s.poker_hand IS NOT NULL
        GROUP BY s.run_id, s.poker_hand
        ORDER BY s.run_id, n_plays DESC
        """,
        ep_params,
    ).df()

    if not hand_type_df.empty:
        st.subheader('Poker Hands Played (Exact Hand Type and Scoring Breakdown)')
        fig_hands = px.bar(
            hand_type_df,
            x = 'poker_hand',
            y = 'pct_of_plays',
            color = 'run_id',
            barmode = 'group',
            title = 'Poker Hand Type Distribution (% of PlayHand Actions)'
        )

    st.plotly_chart(fig_hands, use_container_width = True)
    st.dataframe(hand_type_df, use_container_width = True, hide_index = True)
    st.dataframe(action_df, use_container_width = True, hide_index = True)





"""
TAB 3. Survival and Failure Modes
"""
with tab_survival:
    surv_df = con.execute(
        f"""
        WITH thresholds AS (SELECT UNNEST(range(0, 25)) AS rounds_thresh)
        SELECT
            e.run_id,
            e.deck,
            e.stake,
            t.rounds_thresh AS rounds_beaten_at_least,
            ROUND(100.0 * AVG(CASE WHEN e.rounds_beaten >= t.rounds_thresh THEN 1 ELSE 0 END), 2) AS survival_pct
        FROM episodes e
        CROSS JOIN thresholds t
        WHERE {ep_where}
        GROUP BY e.run_id, e.deck, e.stake, t.rounds_thresh
        ORDER BY e.run_id, e.deck, e.stake, t.rounds_thresh
        """,
        ep_params,
    ).df()

    surv_df['series'] = (
        surv_df['run_id']
        + ' ('
        + surv_df['deck']
        + ' . '
        + surv_df['stake'].map(format_stake)
        + ')'
    )

    max_round = int(
        con.execute(
            f"SELECT COALESCE(MAX(e.rounds_beaten), 0) FROM episodes e WHERE {ep_where}",
            ep_params,
        ).fetchone()[0]
    )

    surv_plot = surv_df[surv_df['rounds_beaten_at_least'] <= max(max_round + 2, 4)]

    fig_surv = px.line(
        surv_plot,
        x = 'rounds_beaten_at_least',
        y = 'survival_pct',
        color = 'series',
        markers = True,
        title = 'Survival Curve (% of Runs Beating >= N Blinds)',
    )

    st.plotly_chart(fig_surv, use_container_width = True)

    reason_df = con.execute(
        f"""
        SELECT e.run_id, e.deck, e.stake, e.end_reason, COUNT(*) AS episodes
        FROM episodes e
        WHERE {ep.where}
        GROUP BY e.run_id, e.deck, e.stake, e.end_reason
        ORDER BY e.run_id, e.deck, e.stake, episodes DESC
        """,
        ep_params,
    ).df()

    reason_df['stake'] = reason_df['stake'].map(format_stake)
    st.subheader('Episode Termination Reasons (Sanity Check for Refusals / Unported Steps)')
    st.dataframe(reason_df, use_container_width = True, hide_index = True)

    death_df = con.execute(
        f"""
        SELECT e.run_id, e.deck. e.stake. e.death_blind, e.death_chip_ratio
        FROM episodes e
        WHERE {ep_where} AND NOT e.won
        """,
        ep_params,
    ).df()

    if not death_df.empty:
        fig_death = px.histogram(
            death_df,
            x = 'death_chip_ratio',
            color = 'run_id',
            nbins = 20,
            barmode = 'overlay',
            opacity = 0.65,
            title = 'How Close to Clearing the Fatal Blind? (Chips / Target Chips on Loss)',
        )

        st.plotly_chart(fig_death, use_container_width = True)





"""
TAB 4. Economy and Jokers
"""
with tab_economy:
    econ_df = con.execute(
        f"""
        SELECT
            e.run_id,
            e.deck,
            e.stake,
            ROUND(AVG(e.peak_dollars), 2) AS avg_peak_dollars,
            ROUND(AVG(e.final_dollars), 2) AS avg_final_dollars,
            ROUND(AVG(e.cards_bought), 2) AS avg_cards_bought,
            ROUND(AVG(e.buy_and_uses), 2) AS avg_buy_and_use,
            ROUND(AVG(e.boosters_opened), 2) AS avg_boosters,
            ROUND(AVG(e.shop_rerolls), 2) AS avg_rerolls,
            ROUND(AVG(e.jokers_sold), 2) AS avg_jokers_sold,
            ROUND(AVG(e.blinds_skipped), 2) AS avg_blinds_skipped
            ROUND(AVG(e.final_joker_count), 2) AS avg_final_jokers
        FROM episodes e
        WHERE {ep_where}
        GROUP BY e.run_id, e.deck, e.stake
        """,
        ep_params,
    ).df()

    econ_df['stake'] = econ_df['stake'].map(format_stake)
    st.subheader('Economy and Granular Shop Activity')
    st.dataframe(econ_df, use_container_width = True, hide_index = True)

    joker_rows = con.execute(
        f"""
        SELECT e.run_id, e.deck, e.stake, e.rounds_beaten, e.final_jokers_json
        FROM episodes e
        WHERE {ep_where} AND e.final_joker_count > 0
        """,
        ep_params,
    ).df()

    if joker_rows.empty:
        st.info('No Jokers were owned at episdoe end in the filtered episodes yet.')
    else:
        exploded = []
        for row in joker_rows.itertuples():
            for jk in json.loads(row.final_jokers_json):
                exploded.append(
                    {
                        'run_id': row.run_id,
                        'deck': row.deck,
                        'stake': format_stake(row.stake),
                        'joker': jk,
                        'rounds_beaten': row.rounds_beaten,
                    }
                )
        jk_df = (
            pd.DataFrame(exploded)
            .groupby(['run_id', 'deck', 'stake', 'joker'], as_index = False)
            .agg(times_held = ('rounds_beaten', 'count'), avg_rounds = ('rounds_beaten', 'mean'))
            .sort_values('times_held', ascending = False)
            .head(25)
        )

        st.subheader('Most Frequently Held Jokers')
        st.dataframe(jk_df, use_container_width = True, hide_index = True)





"""
TAB 5. Episode Replay and Training Curves
"""
with tab_replay:
    st.subheader('Turn-by-Turn Episode Replay Inspector')
    replay_run = st.selectbox('Run', options = selected_runs)
    replay_where, replay_params = build_filters([replay_run], selected_decks, selected_stakes, alias = 'e')

    ep_list = con.execute(
        f"""
        SELECT
            e.episode_id, e.seed, e.deck, e.stake,
            e.rounds_beaten, e.ante_reached, e.end_reason,
            e.total_steps, ROUND(e.total_reward, 3) AS reward
        FROM episodes e
        WHERE {replay_where}
        ORDER BY e.rounds_beaten DESC, e.total_reward DESC
        LIMIT 100
        """,
        replay_params,
    ).df()

    if ep_list.empty:
        st.info('No episodes match the current Deck / Stake filter for this run.')
    else:
        ep_choice = st.selectbox(
            'Episode (sorted by best rounds beaten)',
            options = ep_list['episode_id'].tolist(),
            format_func = lambda eid: (
                f"Ep {eid} | {ep_list.loc[ep_list['episode_id'] == eid, 'deck'].iloc[0]} . "
                f"{format_stake(ep_list.loc[ep_list['episode_id'] == eid, 'stake'].iloc[0])} |  "
                f"Seed {ep_list.loc[ep_list['episode_id'] == eid, 'seed'].iloc[0]} | "
                f"ROunds: {ep_list.loc[ep_list['episode_id'] == eid, 'rounds_beaten'].iloc[0]} | "
                f"{ep_list.loc[ep_list['episode_id'] == eid, 'end_reason'].iloc[0]} | "
                f"Steps: {ep_list.loc[ep_list['episode_id'] == eid, 'total_steps'].iloc[0]}"
            ),
        )

        step_trace = con.execute(
            """
            SELECT
                step_idx, phase_before, ante, round, blind_on_deck,
                action_type, is_free_move, entity_target,
                num_cards_selected, card_indices_json,
                legal_actions_count,
                poker_hand, selected_cards,
                ROUND(score_chips, 1) AS chips,
                ROUND(score_mult, 1) AS mult,
                ROUND(chips_scored, 1) AS total_scored,
                score_debuffed AS debuffed,
                ROUND(action_prob, 4) AS prob,
                ROUND(policy_entropy, 2) AS entropy,
                ROUND(chips_scored, 1) AS chips_scored,
                ROUND(chips_after, 1) AS chips_after,
                ROUND(blind_chips, 1) AS target,
                dollars_after AS dollars,
                hands_left, discards_left, joker_count,
                ROUND(reward, 4) AS reward
            FROM steps
            WHERE run_id = ? AND episode_id = ?
            ORDER BY step_idx
            """,
            [replay_run, int(ep_choice)],
        ).df()

        st.dataframe(step_trace, use_container_width = True, hide_index = True)

    st.divider()
    st.subheader('Training Curves (Queried Directly from experiments/*/progress.csv)')
    csv_files = sorted(EXP_DIR.glob('*/progress.csv'))
    if not csv_files:
        st.info('No experiments/*/progress.csv files found.')
    else:
        csv_paths = [str(p) for p in csv_files]
        train_df = duckdb.execute(
            'SELECT * FROM read_csv_auto(?, union_by_name = true, filename = true)',
            [csv_paths],
        ).df()

        train_df['train_run'] = train_df['filename'].apply(lambda p: Path(p).parent.name)
        metric_options = [
            c
            for c in train_df.columns
            if c not in ('filename', 'train_run', 'time/total_timesteps')
            and pd.api.types.is_numeric_dtype(train_df[c])
        ]

        default_metric = (
            'balatro/rounds_beaten' if 'balatro_rounds_beaten' in metric_options else metric_options[0]
        )
        chosen_metric = st.selectbox(
            'Training Metric',
            options = metric_options,
            index = metric_options.index(default_metric),
        )

        fig_train = px.line(
            train_df.sort_values('time/total_timesteps'),
            x = 'time/total_timesteps',
            y = chosen_metric,
            color = 'train_run',
            markers = True,
            title = f'Training Progress: {chosen_metric}',
        )

        st.plotly_chart(fig_train, use_container_width = True)

    
