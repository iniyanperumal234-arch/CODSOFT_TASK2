# Tic-Tac-Toe AI using Minimax

A simple Python project for the CodSoft Artificial Intelligence Internship (Task 2).
Play Tic-Tac-Toe against a computer opponent that uses the **Minimax algorithm** to
choose its moves.

## Features

- Human vs AI gameplay
- Human plays as `X`; computer plays as `O`
- Minimax searches possible future moves
- The AI plays optimally, so it cannot be forced to lose
- Checks for wins, draws, invalid input, and occupied positions
- Uses only Python's standard library (no extra packages required)

## Requirements

- Python 3.8 or newer

## How to run

1. Download or clone this repository.
2. Open a terminal in the project folder.
3. Run:

   ```bash
   python main.py
   ```

   On some systems, use `python3 main.py`.

## How to play

The board shows numbers in empty positions. Enter a number from `1` to `9`
to place your `X`.

```text
 1 | 2 | 3
---+---+---
 4 | 5 | 6
---+---+---
 7 | 8 | 9
```

The computer then selects its move as `O`. The game ends when a player wins
or all nine positions are filled.

## How the Minimax algorithm works

Minimax is a search algorithm used in two-player games.

1. The AI tries each available move.
2. For each move, it explores the possible replies from the human player.
3. It continues exploring until it reaches a win, loss, or draw.
4. It assigns scores:
   - AI win: positive score
   - Human win: negative score
   - Draw: zero
5. The AI chooses the move with the highest score.

The algorithm also uses the search depth to prefer winning sooner and, if a
loss cannot be avoided, to delay the loss.

## Project structure

```text
tic_tac_toe_ai/
├── main.py
├── README.md
├── requirements.txt
└── .gitignore
```

## Concepts used

- Python functions and lists
- Conditional statements and loops
- Game trees and recursive search
- Minimax decision-making algorithm

## Internship task

**Task 2 – Tic-Tac-Toe AI**

Implement an AI agent that plays Tic-Tac-Toe against a human player using
Minimax, with or without Alpha-Beta Pruning.

## Author

Add your name and internship details here before publishing.
