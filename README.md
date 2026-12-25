# Fullhouse Hackathon 2026 poker bot
 
A 6-max No-Limit Texas Hold'em bot written in Python for the Fullhouse Hackathon 2026. It is a heuristic, exploitative, range-aware tight-aggressive bot. There is no GTO/CFR solver or neural network: each decision is worked out live.
 
**Result:** 14th overall out of 500+ bots, after qualifying for the top 64 live finals at UCL East.
 
| Stage | Seed | Win rate (BB/100) |
|---|---|---|
| Early qualifier | about 74th | +960 |
| Finals seeding | 31st | +2,276 |
| Finals | 14th overall | |
 
## What is Fullhouse?
 
[Fullhouse Hackathon](https://fullhousehackathon.com) is a poker bot competition in London, billed by its organisers as the UK's first quant poker bot competition. Entrants do not play poker themselves. Each writes a Python program that plays No-Limit Texas Hold'em on its own against other entrants' programs, with no human input once a match starts.
 
It draws students interested in quantitative finance, because poker and trading share the same problems: deciding under uncertainty, sizing risk and adapting to opponents.
 
- **When and where:** advertised for 1 to 5 June 2026 in London, with live finals at UCL East
- **Field:** more than 500 bots
- **Organiser:** Mykhailo Batvinov and the Fullhouse team
- **Sponsors:** included Jane Street, Susquehanna (SIG), Qube Research & Technologies, Quadrature, Five Rings, Teza Technologies, Da Vinci and Trackr
- **Prizes:** cash prizes, including £3,000 for first place, plus the chance to meet the sponsoring firms
 
## How the tournament works
 
1. **Qualifiers:** bots are uploaded to the Fullhouse portal and play 6-player matches lasting hundreds of hands, each starting with a fresh 10,000 chips. Swiss pairing means bots are matched against others with similar results so far.
2. **Ranking:** bots are ranked by chips won or lost per 100 hands, measured in big blinds (BB/100), a standard poker win-rate measure.
3. **Finals:** the top 64 qualify for the live finals. Chips count across the finals, so losing a whole stack is very costly and winning all opponents' chips is very valuable.
4. **Final table:** the top 6 play until one bot is left.
 
### Limits on each bot
 
- 2 seconds per decision, otherwise the hand is folded automatically
- 0.5 CPU core and 768 MB of RAM
- Sandboxed, with no network access and no file writes during play
 
## The core idea: range-aware equity
 
Equity against two random cards badly overrates hands like one pair when an opponent is betting hard. When facing a post-flop bet, this bot instead:
 
1. Estimates what fraction of hands the bettor plausibly holds. It starts wide and narrows for re-raised pots, large bets, second and third barrels, and river bets. It widens for very aggressive players and short-handed tables, and narrows for tight ones.
2. Ranks every possible opponent holding on the current board and takes that top fraction as the value range.
3. Mixes in a share of bluffs from the weaker hands (12% against tight players, 28% by default, 45% against very aggressive ones).
4. Runs Monte Carlo simulations against that range and compares the result with the pot odds.
 
It also avoids committing its stack on a thin edge with one pair or worse.
 
Equity against random hands is still used when deciding whether to bet or bluff.
 
## Opponent modelling
 
Fold, raise and call frequencies are tracked per opponent from the action log.
 
| Type | Signal | Effect |
|---|---|---|
| Maniac | Raises 42% or more of actions | Assume a wider range and more bluffs |
| Nit | Folds 40%+ and raises 18% or less | Assume a stronger range |
| Calling station | Calls 36%+ and folds under 24% | Bet thinner for value, bluff less |
 
## Strategy
 
**Pre-flop**
- Hands are given a score based on pairs, high cards, suitedness and connectedness
- At 12 big blinds or fewer, it mostly plays shove or fold
- Defends against 3-bets by price and position, with an occasional 4-bet bluff using suited wheel aces
- Steals and defends much wider as the table gets shorter
 
**Post-flop**
- Value bets and raises scaled to equity and stack depth
- Flop donk bets and turn probes on suitable spots
- Caution on flush and straight boards without a strong enough hand
- Large river bets with strong hands, plus some bluffs against players who fold often
 
## Reliability
 
- The button is reconstructed from the blind posts every hand, because seats are re-indexed as players bust
- A 0.9 second internal deadline stops the simulation loops well before the 2 second limit
- A warm-up call initialises the evaluator before the first timed decision
- Any unexpected error results in a check or fold, not a crash
 
## How it improved
 
Raw match hand histories were downloaded and each match reconstructed chip by chip. The biggest leak turned out to be roughly two hands per match where the bot lost its stack with weak made hands. Range-aware equity was the fix. Later changes fixed decision timeouts, made the bot more aggressive, and adapted its ranges for short-handed play.
 
## Running it
 
Requires Python 3.10. [eval7](https://pypi.org/project/eval7/) is recommended:
 
```bash
pip install eval7
```
 
Without it, the bot falls back to a much slower pure Python evaluator, uses fewer simulations and does not do range-based equity.
 
The tournament engine is not included. The entry point is `decide(game_state)`, which returns an action:
 
```python
from bot import decide
 
state = {
    "hand_id": "demo-1",
    "street": "flop",
    "your_cards": ["As", "Kd"],
    "community_cards": ["Ah", "7c", "2d"],
    "pot": 600,
    "amount_owed": 200,
    "can_check": False,
    "current_bet": 200,
    "min_raise_to": 400,
    "your_stack": 9800,
    "your_bet_this_street": 0,
    "seat_to_act": 0,
    "players": [
        {"seat": 0, "bot_id": "me", "state": "active", "stack": 9800, "bet_this_street": 0},
        {"seat": 1, "bot_id": "villain", "state": "active", "stack": 9600, "bet_this_street": 200},
    ],
    "action_log": [
        {"seat": 1, "action": "small_blind"},
        {"seat": 0, "action": "big_blind"},
        {"seat": 1, "action": "raise"},
    ],
}
 
print(decide(state))
```
 
