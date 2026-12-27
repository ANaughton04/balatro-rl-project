# Balatro RL Agent — Master Project Outline

**Goal:** Achieve a ≥50% win rate on Red Deck, White Stake, then expand to all 150 Jokers and higher decks/stakes.  
**Workflow:** Step 0 is managed independently; Steps 1–11 will be tackled sequentially, one at a time.

- [ ] **0.** Read other people's progress and their thought-process to gain an understanding into already found bottlenecks. *(Managed independently)*
- [x] **1.** Install Jackdaw Python environment and set up everything.
- [ ] **2.** Fix current pipeline to work on a basic level (running for 100K steps, logging info, etc.).
- [ ] **3.** Create a DuckDB analytics dashboard + BalatroBot bridge. Collect logging and visualizations (such as agent actually playing real-life Balatro) and watching its progress.
- [ ] **4.** Separate RL agent into Exact Tactical Layer (ETL) + Strategic Layer (RL agent) architecture.
- [ ] **5.** Encode Joker space. Start with sub-sample of all 150 Jokers for simplicity.
- [ ] **6.** Create a baseline that can consistently clear Antes 1–3 (>50%).
  - [ ] **A.** Manage reward shaping to prioritize future deck-building and joker builds for end game efficiency.
  - [ ] **B.** Use feature extractors to understand what the RL agent is prioritizing.
- [ ] **7.** Beat Antes 4–6 (>50%).
  - [ ] **A.** Maybe train only on Antes 4–6 and combine that state with the Antes 1–3 state into one architecture.
- [ ] **8.** Get Antes 7–8 at >50%.
- [ ] **9.** Combine all working states into one RL agent to beat a full 8-ante run at >50%.
- [ ] **10.** Expand Joker space to all 150 Jokers.
- [ ] **11.** Increase difficulty to other decks and other stakes.