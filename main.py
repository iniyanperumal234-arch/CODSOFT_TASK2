"""
Tic-Tac-Toe AI using the Minimax algorithm.

Run:
    python main.py

You play as X. The AI plays as O.
"""

HUMAN = "X"
AI = "O"
EMPTY = " "


def print_board(board):
    """Display the board with position numbers for empty cells."""
    cells = []
    for index, value in enumerate(board):
        cells.append(value if value != EMPTY else str(index + 1))

    print()
    print(f" {cells[0]} | {cells[1]} | {cells[2]} ")
    print("---+---+---")
    print(f" {cells[3]} | {cells[4]} | {cells[5]} ")
    print("---+---+---")
    print(f" {cells[6]} | {cells[7]} | {cells[8]} ")
    print()


def check_winner(board, player):
    """Return True if the given player has a winning line."""
    winning_combinations = [
        (0, 1, 2), (3, 4, 5), (6, 7, 8),  # Rows
        (0, 3, 6), (1, 4, 7), (2, 5, 8),  # Columns
        (0, 4, 8), (2, 4, 6)              # Diagonals
    ]

    for a, b, c in winning_combinations:
        if board[a] == board[b] == board[c] == player:
            return True
    return False


def is_draw(board):
    """Return True when the board is full and nobody has won."""
    return EMPTY not in board and not check_winner(board, HUMAN) and not check_winner(board, AI)


def minimax(board, depth, is_maximizing):
    """
    Explore possible moves and return the best score.

    AI win  = positive score
    Human win = negative score
    Draw = zero
    Depth makes the AI prefer a quicker win and a slower loss.
    """
    if check_winner(board, AI):
        return 10 - depth
    if check_winner(board, HUMAN):
        return depth - 10
    if EMPTY not in board:
        return 0

    if is_maximizing:
        best_score = float("-inf")
        for index in range(9):
            if board[index] == EMPTY:
                board[index] = AI
                score = minimax(board, depth + 1, False)
                board[index] = EMPTY
                best_score = max(best_score, score)
        return best_score

    best_score = float("inf")
    for index in range(9):
        if board[index] == EMPTY:
            board[index] = HUMAN
            score = minimax(board, depth + 1, True)
            board[index] = EMPTY
            best_score = min(best_score, score)
    return best_score


def find_best_move(board):
    """Choose the empty cell with the highest Minimax score."""
    best_score = float("-inf")
    best_move = None

    for index in range(9):
        if board[index] == EMPTY:
            board[index] = AI
            score = minimax(board, 0, False)
            board[index] = EMPTY

            if score > best_score:
                best_score = score
                best_move = index

    return best_move


def get_human_move(board):
    """Read and validate the human player's move."""
    while True:
        choice = input("Choose a position (1-9): ").strip()

        if not choice.isdigit() or not 1 <= int(choice) <= 9:
            print("Please enter a number from 1 to 9.")
            continue

        index = int(choice) - 1
        if board[index] != EMPTY:
            print("That position is already taken. Try another.")
            continue

        return index


def play_game():
    """Run one complete game."""
    board = [EMPTY] * 9

    print("=" * 35)
    print("       TIC-TAC-TOE AI")
    print("   You are X | Computer is O")
    print("       Powered by Minimax")
    print("=" * 35)
    print_board(board)

    while True:
        # Human's turn
        human_move = get_human_move(board)
        board[human_move] = HUMAN
        print_board(board)

        if check_winner(board, HUMAN):
            print("Congratulations! You win!")
            break
        if is_draw(board):
            print("It's a draw!")
            break

        # AI's turn
        print("AI is thinking...")
        ai_move = find_best_move(board)
        board[ai_move] = AI
        print(f"AI chooses position {ai_move + 1}.")
        print_board(board)

        if check_winner(board, AI):
            print("AI wins! Better luck next time.")
            break
        if is_draw(board):
            print("It's a draw!")
            break


if __name__ == "__main__":
    play_game()
