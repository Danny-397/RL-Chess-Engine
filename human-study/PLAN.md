# How people think while playing chess: do we know when to stop and think?

Part 2 of the RL Chess project. Part 1 asked how a machine learns chess. This part
asks how people think while they play it.

**The test case:** after a loss, do players drift from their normal pattern of when to
think?

**Status: LOCKED, 2026-12-28.** Locked before the November games were downloaded. The
effect of a real loss has not been looked at in any data. From here, changes are dated
notes at the bottom. The items still marked [decide] concern the essay and the
schedule, not the test.

## One question, three ways of looking at it

| Part | Subject it draws on | What it produces |
|---|---|---|
| **1. The study** (the core) | Computer science, statistics, psychology | One tested answer from many players |
| **2. The decision diary** | Self-knowledge, writing | Your own judgment, checked against the engine |
| **3. The essay** | Philosophy, economics, law | 800 to 1,000 words for a reader who knows no chess or code |

Parts 2 and 3 are small on purpose. If time runs short, the essay can use only the
2016 paper, the judges paper and the diary.

## The slump: the same question in sport

A scorer goes a few games without a goal and it gets into their head. A chess player
loses and plays the next game differently. Are these the same thing?

- **They may go wrong in opposite ways.** After a loss, chess players move slightly
  *faster*. Research on pressure in golf and baseball suggests athletes can do worse
  by thinking *too much* about a skill that should be automatic. That work is about
  pressure, not slumps, so the link is an idea, not a finding.
- **Some slumps may be luck.** Even a steady scorer has dry spells by chance. In 1985
  Gilovich, Vallone and Tversky argued that basketball's "hot hand" was an illusion.
  In 2018 Miller and Sanjurjo showed the method was biased, which reopened the debate.
  Our bad-day test asks a related question: did losing change anything, or does it
  only look that way?

The slump belongs in the essay. It is not a second data study, and the chess results
cannot prove anything about sport.

## The question

Good players do not think equally long on every move. They play easy moves quickly
and save time for the moves where thinking helps.

**After a loss, does that pattern get weaker?**

Two players can both speed up by 3%. One hurries every move alike. The other stops
slowing down for the positions where people normally slow down. Average speed cannot
tell them apart. This study can.

## What is already known, and what is new

| Earlier work | What it found | What it leaves open |
|---|---|---|
| [Anderson, Kleinberg, Mullainathan 2016](https://arxiv.org/abs/1606.04956) | A position's difficulty predicts mistakes better than skill or time | Uses endgames with six or fewer pieces and 3-minute games. We found nothing in it on the previous game's result, but part was read only in summary |
| [Russek et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12553403/) | People think longer where thinking helps more | Whether a loss changes that |
| [Breytenbikher 2026](https://github.com/romanbreyten/chess-tilt) | Play is about 4 to 7 rating points worse after a loss; no drop after a 30-minute break | Uses results only, not moves; cannot separate tilt from a bad day |
| [FlawChess 2026](https://stories.flawchess.com/tilt/) | Moves 3 to 20 are 1.5 to 4% faster after a loss than after a win; how you lost matters little; no evidence breaks help | *Which* moves get faster |

**New here:** joining the two lines of work. One studies where people think. The other
studies what losing does. We found no study that asks whether losing changes where
people think. That was a short search, not a full review.

**To do before locking:** read all four properly, plus
[this 2026 paper](https://www.nature.com/articles/s41598-026-82917-5) on mistakes in
one million games, whose page would not load.

## Data

- **Source:** the [Lichess open database](https://database.lichess.org/), free to use
  (CC0). It records each player's clock after every move, to the second.
- **Size:** a recent month is about 30 GB, too big for this laptop (14 GB free). We
  read the first part of a month as a stream and keep only the games we need.
- **Two separate months:** October 2026 to build and test the method, November 2026
  kept closed for the final answer. Some players will appear in both.
- **Games:** rated, standard chess, 5 to 10 minutes per side plus at most 5
  seconds a move, no bots. Faster games
  are left out because whole-second clocks are too coarse for them.
- **Which games:** a player's game with one decided game close before it and one close
  after it (within 10 minutes). Those neighbours can be any rated speed. Up to 4 games
  per player and 10 moves per game, picked at random.
- **Privacy:** usernames are replaced with codes, and no player is named.

## Measurements

**Thinking time.** Clock before the move, minus clock after, plus any increment.

**Usual time.** How long players normally give this kind of position. It is learned
from October games and then applied, unchanged, to November. It uses only what the
player can see before moving: whether they can recapture, are in check or have a piece
in danger, how many moves and captures there are, and how many pieces are left. It
never uses the move they chose.

**The pattern.** How closely a player's time follows usual time. A strong pattern means
slowing down where people normally do. A weak one means every move gets about the same.

**Moves left out:** each player's first 10 (often memorized), positions with one legal
move, and moves with under 30 seconds left.

## The comparison

Compare each player with themselves: games after a loss against games after a win.

- **One main number:** how much weaker the pattern is after a loss, in percent.
- **Held constant:** time left, move number, colour, rating gap, time control, how far
  into the session, and whether it is a rematch.
- **Uncertainty:** redraw whole players at random many times and take the middle 95%,
  because moves by one player are not independent.

## The bad-day test

A loss may not cause anything. Someone tired both loses and thinks badly.

So we also look at the game **before** a loss. A loss that has not happened yet cannot
upset anyone.

- The pattern is weaker only **after** losses: fits a reaction to losing.
- It is just as weak **before** losses: fits a bad day.

This is a clue, not proof. Thinking badly in one game can also carry into the next.

## What counts as an answer

| Answer | Rule |
|---|---|
| **Yes** | The whole range shows a weaker pattern, and the best estimate is at least 10% weaker |
| **No** | The whole range is smaller than a 10% change either way |
| **Inconclusive** | Anything else |

- The 10% line (confirmed by the student, 2026-12-28): smaller changes would be hard to call important, and the
  study cannot reliably catch them.
- A "yes" is called a reaction to losing only if the pattern is clearly weaker after
  losses than before them. Otherwise it is "yes, maybe a bad day".
- **A "yes" does not mean worse judgment.** Usual is not the same as wise.
- A "no" is still a finding: people speed up after a loss but keep their pattern.

## Secondary checks (they cannot change the answer)

1. Do players speed up overall after a loss? Earlier work says yes. If we do not see
   it, something may be wrong with our method.
2. Is the change different for lower-rated and higher-rated players?

## What the trial showed

The first plan used a chess engine to score how much extra thinking would help. On real
games that score barely predicted thinking time (0.04 to 0.06 extra log time per SD;
0.35 had been guessed), so it would have needed millions of positions. Usual time does
much better (0.32) and needs no engine. The two are only weakly linked (0.15), which is
why a "yes" cannot be called worse judgment.

**What it can detect.** Real October thinking times, shuffled win/loss labels, and a
planted effect: 79,631 moves, 100 runs per row (`planted.py`, `detection.txt`). The real
test should have about twice as many moves.

| Planted | Yes, reaction | Yes, maybe a bad day | No | Inconclusive |
|---|---|---|---|---|
| Nothing | 0% | 0% | 99% | 1% |
| 10% faster, same pattern | 0% | 0% | 98% | 2% |
| Pattern 5% weaker | 1% | 0% | 65% | 34% |
| Pattern 10% weaker | 45% | 0% | 3% | 52% |
| Pattern 15% weaker | 98% | 0% | 0% | 2% |
| Bad day, losing does nothing | 4% | 96% | 0% | 0% |

So it will catch a 15% change, catch one right at 10% about half the time, and usually
call a 5% change "no". "No" means "not big enough to matter", not "zero". A strong bad
day is mistaken for a reaction to losing about 4% of the time.

## The decision diary

Play 20 games of 10 minutes. After each one, **before** looking at the engine:

1. Mark the three moves you think mattered most.
2. Say whether you gave each one enough time.
3. Write one honest line about your mood.

Then compare your three moves with the engine's three. This is one person and 20
games, so it is a story that helps explain the question. It is **not evidence** and is
never mixed with the study's results.

## The essay

Written by you. Possible questions, choose one **[decide]**:

- A slump: is it in the player's head, in the numbers, or in the eye of the person
  watching?
- If you cannot tell when your judgment is slipping, how much should you trust it?
- When should a machine be allowed to say "slow down", and who decides?
- What does chess leave out about decisions that affect other people, such as a
  judge's?

Reading: the 2016 chess paper; the introduction to *Human Decisions and Machine
Predictions*; one short philosophy reading on self-knowledge **[decide]**.

## Known weaknesses

- Each month's slice is its first few hours (about 900,000 games), not a random sample
  of the month.
- Usual time is an average habit. Leaving it can be good or bad.
- It explains only about 14% of the ups and downs in thinking time.
- Clock time is not thinking time. People get distracted.
- We only see players who kept playing. The most upset may have quit.
- Games against others on another site, or outside the chosen speeds, are invisible.
- It covers online chess, not decisions in general.

## Steps

1. **You:** read the 2016 paper and Russek et al. Note what surprised you.
2. **You:** settle the [decide] items and write your prediction.
3. Build the analysis and test it. *Done 2026-12-28.*
4. Trial on October. *Done 2026-12-28.*
5. Lock the plan, then download the same-sized slice of November.
6. Run once on the closed month.
7. **You:** write the conclusions and the essay.

The diary can start now and runs alongside steps 1 to 6.

**Stop rule:** if this is not finished by **[decide: suggested
2027-01-20]**, the letter describes it as work in progress, or leaves it out.

## Your decisions

1. The question, in your own words.
2. How big a change would matter to you: 5%, 10%, 20%?
3. What is your stop date?

## My prediction

*Write this before any real data is used: yes, no or inconclusive, how sure you are,
and why. Then say whether you expect the bad-day test to pass.*

<!-- PREDICTION START -->
After a loss, I think players will rush to make make moves and in there head be like that they need to win this game to gain elo
<!-- PREDICTION END -->

*Note, not part of the prediction: these are the student's own words, unedited, sent on
2026-12-28 before any result existed. They predict rushing, and point to the loss as the
cause rather than a bad day. They do not say separately whether the normal pattern gets
weaker, which is the main question, or how sure they are. So the speed check tests this
prediction most directly.*

## How to run it

    pip install numpy chess zstandard
    python read_games.py october.pgn.zst october.csv 10000
    python features.py october.csv october.npz
    python planted.py october.npz
    python final.py october.npz november.npz     (once; refuses without a prediction)

## Change log

- 2026-12-28: prediction added, 10% line confirmed, plan locked.

- 2026-12-28: first draft, then widened to one question with three parts, and the slump
  idea added.
- 2026-12-28: after the trial, the engine score was replaced by usual time and the
  question changed from "worse judgment" to "drift from the normal pattern". The check
  on engine-scored mistakes was dropped. No real effect of a loss had been seen.
- 2026-12-28, after the test: **the answer is NO** (`results.txt`). The pattern was 0.8%
  weaker after a loss (95% range 3.4% weaker to 1.7% stronger), well inside the 10%
  line. 225,839 moves by 10,000 players. Players did move about 4.6% faster after a loss
  than after a win.
- 2026-12-28, after the test: **a mistake found.** The October table was built from a
  file still being written, so it held 158,072 of the intended 221,077 moves. The test
  was not rerun. Usual times for the November moves are almost identical either way
  (correlation 0.9999), so it cannot have changed the answer in any way that matters.
  The detection table above also used the smaller October file.
- 2026-12-28, after the test, exploratory (`exploratory.py`, `exploratory.txt`): players
  were already 1.6% faster in the game before a loss. The extra 3.1% after one fits a
  reaction to losing, but this comparison was not planned in advance.
