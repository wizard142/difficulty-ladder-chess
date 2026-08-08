"""
A from-scratch chess engine: alpha-beta search + hand-crafted evaluation.

No neural nets, no ML APIs, no cloud calls. Everything the engine "knows"
about chess is encoded directly as search algorithms and evaluation weights.

Board representation and legal move generation are provided by the
`python-chess` library (rules of chess only -- castling, en passant,
promotion, check/checkmate/stalemate detection, threefold repetition, the
50-move rule). All *thinking* -- search and evaluation -- is custom code
below.

Install dependency:
    pip install python-chess

Run:
    python3 chess_engine.py                 # play a game in the terminal
    python3 chess_engine.py --color black    # play as black
    python3 chess_engine.py --depth 5        # fixed search depth
    python3 chess_engine.py --movetime 3000  # 3000 ms per engine move
    python3 chess_engine.py --benchmark      # node-count / speed benchmark
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, wait

import chess
import chess.polyglot

# =============================================================================
# 1. EVALUATION
# =============================================================================
# Classic hand-crafted evaluation: material + piece-square tables (tapered
# between a middlegame and an endgame table) + mobility + king safety +
# pawn structure + a few well-known bonuses (bishop pair, rooks on open
# files, rook on the 7th rank).

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

# Game-phase weights used to blend the middlegame/endgame piece-square
# tables. TOTAL_PHASE is the value at the start of the game (all pieces on
# board); as pieces get traded off the position slides toward the endgame
# table.
PHASE_WEIGHTS = {
    chess.PAWN: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 1,
    chess.ROOK: 2,
    chess.QUEEN: 4,
    chess.KING: 0,
}
TOTAL_PHASE = 2 * (4 * PHASE_WEIGHTS[chess.KNIGHT]
                    + 4 * PHASE_WEIGHTS[chess.BISHOP]  # not used (2 each) but kept generic
                    )
# Recompute properly for 2N+2B+2R+1Q per side:
TOTAL_PHASE = 2 * (2 * PHASE_WEIGHTS[chess.KNIGHT] + 2 * PHASE_WEIGHTS[chess.BISHOP]
                    + 2 * PHASE_WEIGHTS[chess.ROOK] + 1 * PHASE_WEIGHTS[chess.QUEEN])

# ---------------------------------------------------------------------------
# Piece-square tables, written visually rank8 -> rank1, file a -> h (i.e.
# index 0 is a8, index 63 is h1). Values are in centipawns, from White's
# point of view. A helper below mirrors these for Black.
# ---------------------------------------------------------------------------

PAWN_MG = [
      0,   0,   0,   0,   0,   0,   0,   0,
     78,  83,  86,  73, 102,  82,  85,  90,
      7,  29,  21,  44,  40,  31,  44,   7,
    -17,  16,  -2,  15,  14,   0,  15, -13,
    -26,   3,  10,   9,   6,   1,   0, -23,
    -22,  -9,   5,  -11, -10,  -2,   3, -19,
    -31,   8,  -7, -37, -36, -14,   3, -31,
      0,   0,   0,   0,   0,   0,   0,   0,
]
PAWN_EG = [
      0,   0,   0,   0,   0,   0,   0,   0,
    178, 173, 158, 134, 147, 132, 165, 187,
     94, 100,  85,  67,  56,  53,  82,  84,
     32,  24,  13,   5,  -2,   4,  17,  17,
     13,   9,  -3,  -7,  -7,  -8,   3,  -1,
      4,   7,  -6,   1,   0,  -5,  -1,  -8,
     13,   8,   8,  10,  13,   0,   2,  -7,
      0,   0,   0,   0,   0,   0,   0,   0,
]
KNIGHT_MG = [
    -66, -53, -75, -75, -10, -55, -58, -70,
     -3,  -6, 100, -36,   4,  62,  -4, -14,
     10,  67,   1,  74,  73,  27,  62,  -2,
     24,  24,  45,  37,  33,  41,  25,  17,
     -1,   5,  31,  21,  22,  35,   2,   0,
    -18,  10,  13,  22,  18,  15,  11, -14,
    -23, -15,   2,   0,   2,   0, -23, -20,
    -74, -23, -26, -24, -19, -35, -22, -69,
]
KNIGHT_EG = [
    -58, -38, -13, -28, -31, -27, -63, -99,
    -25,  -8, -25,  -2,  -9, -25, -24, -52,
    -24, -20,  10,   9,  -1,  -9, -19, -41,
    -17,   3,  22,  22,  22,  11,   8, -18,
    -18,  -6,  16,  25,  16,  17,   4, -18,
    -23,  -3,  -1,  15,  10,  -3, -20, -22,
    -42, -20, -10,  -5,  -2, -20, -23, -44,
    -29, -51, -23, -15, -22, -18, -50, -64,
]
BISHOP_MG = [
    -59, -78, -82, -76, -23, -107, -37, -50,
    -11,  20,  35, -42, -39,  31,   2, -22,
     -9,  39, -32,  41,  52, -10,  28, -14,
     25,  17,  20,  34,  26,  25,  15,  10,
     13,  10,  17,  23,  17,  16,   0,   7,
     14,  25,  24,  15,   8,  25,  20,  15,
     19,  20,  11,   6,   7,   6,  20,  16,
     -7,   2, -15, -12, -14, -15, -10, -10,
]
BISHOP_EG = [
    -14, -21, -11,  -8, -7,  -9, -17, -24,
     -8,  -4,   7, -12, -3, -13,  -4, -14,
      2,  -8,   0,  -1, -2,   6,   0,   4,
     -3,   9,  12,   9, 14,  10,   3,   2,
     -6,   3,  13,  19,  7,  10,  -3,  -9,
    -12,  -3,   8,  10, 13,   3,  -7, -15,
    -14, -18,  -7,  -1,  4,  -9, -15, -27,
    -23,  -9, -23,  -5, -9, -16,  -5, -17,
]
ROOK_MG = [
     35,  29,  33,   4,  37,  33,  56,  50,
     55,  29,  56,  67,  55,  62,  34,  60,
     19,  35,  28,  33,  45,  27,  25,  15,
      0,   5,  16,  13,  18,  -4,  -9,  -6,
    -28, -35, -16, -21, -13, -29, -46, -30,
    -42, -28, -42, -25, -25, -35, -26, -46,
    -53, -38, -31, -26, -29, -43, -44, -53,
    -30, -24, -18,   5,  -2, -18, -31, -32,
]
ROOK_EG = [
     13,  10,  18,  15,  12,  12,   8,   5,
     11,  13,  13,  11,  -3,   3,   8,   3,
      7,   7,   7,   5,   4,  -3,  -5,  -3,
      4,   3,  13,   1,   2,   1,  -1,   2,
      3,   5,   8,   4,  -5,  -6,  -8, -11,
     -4,   0,  -5,  -1,  -7, -12,  -8, -16,
     -6,  -6,   0,   2,  -9,  -9, -11,  -3,
     -9,   2,   3,  -1,  -5, -13,   4, -20,
]
QUEEN_MG = [
      6,   1,  -8, -104,  69,  24,  88,  26,
     14,  32,  60, -10,  20,  76,  57,  24,
     -2,  43,  32,  60,  72,  63,  43,   2,
      1, -16,  22,  17,  25,  20, -13,  -6,
    -14, -15,  -2,  -5,  -1, -10, -20, -22,
    -30,  -6, -13, -11, -16, -11, -16, -27,
    -36, -18,   0, -19, -15, -15, -21, -38,
    -39, -30, -31, -13, -31, -36, -34, -42,
]
QUEEN_EG = [
     -9,  22,  22,  27,  27,  19,  10,  20,
    -17,  20,  32,  41,  58,  25,  30,   0,
    -20,   6,   9,  49,  47,  35,  19,   9,
      3,  22,  24,  45,  57,  40,  57,  36,
    -18,  28,  19,  47,  31,  34,  39,  23,
    -16, -27,  15,   6,   9,  17,  10,   5,
    -22, -23, -30, -16, -16, -23, -36, -32,
    -33, -28, -22, -43,  -5, -32, -20, -41,
]
KING_MG = [
      4,  54,  47, -99, -99,  60,  83, -62,
    -32,  10,  55,  56,  56,  55,  10,   3,
    -62,  12, -57,  44, -67,  28,  37, -31,
    -55,  50,  11,  -4, -19,  13,   0, -49,
    -55, -43, -52, -28, -51, -47,  -8, -50,
    -47, -42, -43, -79, -64, -32, -29, -32,
     -4,   3, -14, -50, -57, -18,  13,   4,
     17,  30,  -3, -14,   6,  -1,  40,  18,
]
KING_EG = [
    -74, -35, -18, -18, -11,  15,   4, -17,
    -12,  17,  14,  17,  17,  38,  23,  11,
     10,  17,  23,  15,  20,  45,  44,  13,
     -8,  22,  24,  27,  26,  33,  26,   3,
    -18,  -4,  21,  24,  27,  23,   9, -11,
    -19,  -3,  11,  21,  23,  16,   7,  -9,
    -27, -11,   4,  13,  14,   4,  -5, -17,
    -53, -34, -21, -11, -28, -14, -24, -43,
]

PST_MG = {
    chess.PAWN: PAWN_MG, chess.KNIGHT: KNIGHT_MG, chess.BISHOP: BISHOP_MG,
    chess.ROOK: ROOK_MG, chess.QUEEN: QUEEN_MG, chess.KING: KING_MG,
}
PST_EG = {
    chess.PAWN: PAWN_EG, chess.KNIGHT: KNIGHT_EG, chess.BISHOP: BISHOP_EG,
    chess.ROOK: ROOK_EG, chess.QUEEN: QUEEN_EG, chess.KING: KING_EG,
}


def _pst_index(square: int, color: bool) -> int:
    """Map a python-chess square (0=a1 ... 63=h8) to an index into the
    visually-written tables above (0=a8 ... 63=h1), mirrored for Black."""
    file = chess.square_file(square)
    rank = chess.square_rank(square)
    if color == chess.WHITE:
        return (7 - rank) * 8 + file
    return rank * 8 + file


def game_phase(board: chess.Board) -> int:
    phase = 0
    for piece_type, weight in PHASE_WEIGHTS.items():
        if weight == 0:
            continue
        phase += weight * len(board.pieces(piece_type, chess.WHITE))
        phase += weight * len(board.pieces(piece_type, chess.BLACK))
    return min(phase, TOTAL_PHASE)


def evaluate(board: chess.Board) -> int:
    """Static evaluation in centipawns from White's perspective (positive
    = good for White). Terminal states (checkmate/stalemate/draw) are
    handled by the search, not here.

    This is called at every leaf node of the search (potentially millions
    of times per move), so it gathers each side's piece placement exactly
    once and reuses it for every sub-score below, instead of re-querying
    the board repeatedly.
    """

    # --- gather piece placement once ----------------------------------------------------
    squares = {}
    for piece_type in PIECE_VALUES:
        squares[(piece_type, chess.WHITE)] = list(board.pieces(piece_type, chess.WHITE))
        squares[(piece_type, chess.BLACK)] = list(board.pieces(piece_type, chess.BLACK))

    phase = 0
    for piece_type, weight in PHASE_WEIGHTS.items():
        if weight:
            phase += weight * (len(squares[(piece_type, chess.WHITE)])
                                + len(squares[(piece_type, chess.BLACK)]))
    phase = min(phase, TOTAL_PHASE)

    # --- material + piece-square tables ------------------------------------------------
    # Every piece contributes both a "middlegame" and an "endgame" score,
    # since good squares change as pieces come off the board (e.g. a king
    # wants to hide in the corner in the middlegame but march to the center
    # in the endgame). We compute both, then blend them below by `phase` --
    # this is the "tapered eval" technique.
    mg_score = 0
    eg_score = 0
    for piece_type, value in PIECE_VALUES.items():
        for square in squares[(piece_type, chess.WHITE)]:
            mg_score += value + PST_MG[piece_type][_pst_index(square, chess.WHITE)]
            eg_score += value + PST_EG[piece_type][_pst_index(square, chess.WHITE)]
        for square in squares[(piece_type, chess.BLACK)]:
            mg_score -= value + PST_MG[piece_type][_pst_index(square, chess.BLACK)]
            eg_score -= value + PST_EG[piece_type][_pst_index(square, chess.BLACK)]

    # Blend middlegame/endgame scores proportionally to how much material
    # is still on the board (phase == TOTAL_PHASE at the start of the game,
    # 0 once only kings and pawns remain).
    score = (mg_score * phase + eg_score * (TOTAL_PHASE - phase)) / TOTAL_PHASE

    # --- bishop pair -------------------------------------------------------------------
    # Two bishops together cover both square colors and are worth a bit
    # more than the sum of their parts -- a well-known chess heuristic.
    if len(squares[(chess.BISHOP, chess.WHITE)]) >= 2:
        score += 30
    if len(squares[(chess.BISHOP, chess.BLACK)]) >= 2:
        score -= 30

    # --- rooks on open / semi-open files ------------------------------------------------
    # A rook with no pawns in front of it (its own or the opponent's) has a
    # fully open file to attack along; with only the opponent's pawns gone
    # from that file, it's "semi-open" -- still valuable, just less so.
    white_pawns = squares[(chess.PAWN, chess.WHITE)]
    black_pawns = squares[(chess.PAWN, chess.BLACK)]
    white_pawn_files = {chess.square_file(s) for s in white_pawns}
    black_pawn_files = {chess.square_file(s) for s in black_pawns}
    for square in squares[(chess.ROOK, chess.WHITE)]:
        f = chess.square_file(square)
        if f not in white_pawn_files and f not in black_pawn_files:
            score += 20
        elif f not in white_pawn_files:
            score += 10
        if chess.square_rank(square) == 6:  # 7th rank
            score += 15
    for square in squares[(chess.ROOK, chess.BLACK)]:
        f = chess.square_file(square)
        if f not in white_pawn_files and f not in black_pawn_files:
            score -= 20
        elif f not in black_pawn_files:
            score -= 10
        if chess.square_rank(square) == 1:  # 7th rank for black
            score -= 15

    # --- pawn structure: doubled / isolated / passed --------------------------------
    score += _pawn_structure(white_pawns, black_pawns, chess.WHITE)
    score -= _pawn_structure(black_pawns, white_pawns, chess.BLACK)

    # --- mobility (cheap approximation based on attacked-square counts) -------------
    score += 2 * _mobility(board, squares, chess.WHITE)
    score -= 2 * _mobility(board, squares, chess.BLACK)

    # --- king safety: penalize a king stuck in the center once pieces are on ------
    if phase > TOTAL_PHASE * 0.6:  # still middlegame-ish
        score += _king_safety(board, chess.WHITE)
        score -= _king_safety(board, chess.BLACK)

    return int(score)


def _pawn_structure(own_squares, enemy_squares, color: bool) -> int:
    bonus = 0
    own_files = [chess.square_file(s) for s in own_squares]
    own_ranks = [chess.square_rank(s) for s in own_squares]
    enemy_fr = [(chess.square_file(s), chess.square_rank(s)) for s in enemy_squares]

    file_counts = {}
    for f in own_files:
        file_counts[f] = file_counts.get(f, 0) + 1
    own_file_set = set(own_files)

    for f, r in zip(own_files, own_ranks):
        # doubled pawns
        if file_counts[f] > 1:
            bonus -= 12

        # isolated pawns (no friendly pawn on adjacent files)
        if (f - 1) not in own_file_set and (f + 1) not in own_file_set:
            bonus -= 15

        # passed pawns: no enemy pawn on same or adjacent file ahead of it
        is_passed = True
        for ef, er in enemy_fr:
            if ef == f - 1 or ef == f or ef == f + 1:
                if (color == chess.WHITE and er > r) or (color == chess.BLACK and er < r):
                    is_passed = False
                    break
        if is_passed:
            advance = r if color == chess.WHITE else 7 - r
            bonus += 10 + advance * advance  # quadratic bonus the further it advances

    return bonus


def _mobility(board: chess.Board, squares, color: bool) -> int:
    # Cheap mobility proxy: sum of attacked squares (via precomputed attack
    # tables) for knights/bishops/rooks/queens. This ignores pins and
    # whose turn it is -- it's a *signal*, not a legal move count -- which
    # keeps it fast enough to call at every node instead of the much more
    # expensive board.legal_moves.count().
    total = 0
    for piece_type in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        for square in squares[(piece_type, color)]:
            total += chess.popcount(board.attacks_mask(square))
    return total


def _king_safety(board: chess.Board, color: bool) -> int:
    king_sq = board.king(color)
    if king_sq is None:
        return 0
    kf = chess.square_file(king_sq)
    kr = chess.square_rank(king_sq)
    bonus = 0
    # pawn shield: reward pawns directly in front of the king
    shield_rank = kr + 1 if color == chess.WHITE else kr - 1
    if 0 <= shield_rank <= 7:
        for f in (kf - 1, kf, kf + 1):
            if 0 <= f <= 7:
                sq = chess.square(f, shield_rank)
                piece = board.piece_at(sq)
                if piece and piece.piece_type == chess.PAWN and piece.color == color:
                    bonus += 8
    return bonus


MATE_SCORE = 100_000


# =============================================================================
# 2. SEARCH: iterative deepening negamax with alpha-beta pruning,
#    a transposition table, quiescence search, null-move pruning and
#    simple move ordering (TT move -> MVV-LVA captures -> killers -> history).
# =============================================================================

EXACT, LOWERBOUND, UPPERBOUND = 0, 1, 2


class TTEntry:
    __slots__ = ("depth", "score", "flag", "move")

    def __init__(self, depth, score, flag, move):
        self.depth = depth
        self.score = score
        self.flag = flag
        self.move = move


class Engine:
    def __init__(self, tt_size_mb: int = 64):
        self.tt = {}
        self.max_tt_entries = (tt_size_mb * 1024 * 1024) // 64  # rough sizing
        self.killers = [[None, None] for _ in range(128)]
        self.history = {}
        self.nodes = 0
        self.start_time = 0.0
        self.time_limit = None
        self.stop_search = False
        self.best_move_root = None

    # -------------------------------------------------------------- utilities
    def _time_up(self) -> bool:
        if self.time_limit is None:
            return False
        if self.nodes % 2048 == 0 and time.time() - self.start_time > self.time_limit:
            self.stop_search = True
        return self.stop_search

    def _mvv_lva(self, board: chess.Board, move: chess.Move) -> int:
        victim = board.piece_at(move.to_square)
        attacker = board.piece_at(move.from_square)
        if victim is None:
            if board.is_en_passant(move):
                return PIECE_VALUES[chess.PAWN] * 10 - PIECE_VALUES[chess.PAWN]
            return 0
        v = PIECE_VALUES[victim.piece_type]
        a = PIECE_VALUES[attacker.piece_type] if attacker else 0
        return v * 10 - a

    def order_moves(self, board: chess.Board, moves, tt_move, ply):
        # Search speed lives or dies on move ordering: the better the first
        # few moves tried are, the more alpha-beta can prune later siblings.
        # Priority, highest first: the move the transposition table already
        # knows is good here -> captures (ranked by MVV-LVA: prefer taking a
        # big piece with a small one) -> promotions -> killer moves (quiet
        # moves that caused a beta cutoff in a sibling position at this same
        # ply) -> history heuristic (moves that have scored well anywhere in
        # the tree so far).
        def key(move):
            if tt_move is not None and move == tt_move:
                return 1_000_000
            if board.is_capture(move):
                return 100_000 + self._mvv_lva(board, move)
            if move.promotion:
                return 90_000
            if self.killers[ply][0] == move:
                return 80_000
            if self.killers[ply][1] == move:
                return 79_000
            return self.history.get((move.from_square, move.to_square), 0)
        return sorted(moves, key=key, reverse=True)

    # -------------------------------------------------------------- quiescence
    def quiescence(self, board: chess.Board, alpha: int, beta: int) -> int:
        # Called once the main search runs out of depth. Only explores
        # captures (never quiet moves) until the position is "quiet" --
        # this stops the engine from, say, stopping its search right after
        # trading a queen for a pawn and thinking it's ahead, just because
        # the recapture happened to fall one ply beyond the search horizon.
        self.nodes += 1
        stand_pat = evaluate(board) if board.turn == chess.WHITE else -evaluate(board)

        # "Stand pat": the side to move could always just not capture
        # anything and take the static evaluation instead, so that's both
        # our baseline score and, if it already beats beta, an immediate cutoff.
        if stand_pat >= beta:
            return beta
        if alpha < stand_pat:
            alpha = stand_pat

        moves = list(board.generate_legal_captures())
        moves = self.order_moves(board, moves, None, 0)

        for move in moves:
            board.push(move)
            score = -self.quiescence(board, -beta, -alpha)
            board.pop()

            if self._time_up():
                return alpha
            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
        return alpha

    # -------------------------------------------------------------- negamax
    def negamax(self, board: chess.Board, depth: int, alpha: int, beta: int,
                ply: int, allow_null: bool = True) -> int:
        self.nodes += 1
        alpha_orig = alpha  # remembered so we know how to classify this node's TT entry later

        # --- draw detection --------------------------------------------------
        # Treating a *twofold* repetition (is_repetition(2)) as a draw, not
        # just the official threefold, is a deliberate simplification: it
        # stops the engine from shuffling into a repeat it doesn't need to,
        # at the small cost of occasionally being too eager to call a draw.
        if board.is_repetition(2) or board.is_fifty_moves() or board.is_insufficient_material():
            return 0

        # --- transposition table probe ------------------------------------------
        # Have we already searched this exact position (reachable by a
        # different move order) to at least this depth? If so, reuse that
        # result instead of redoing the work.
        key = chess.polyglot.zobrist_hash(board)
        tt_entry = self.tt.get(key)
        tt_move = None
        if tt_entry is not None:
            tt_move = tt_entry.move  # used for move ordering below even on a partial hit
            if tt_entry.depth >= depth:
                if tt_entry.flag == EXACT:
                    return tt_entry.score  # the stored score is the true value, done
                elif tt_entry.flag == LOWERBOUND:
                    alpha = max(alpha, tt_entry.score)  # search failed high last time -- tighten alpha
                elif tt_entry.flag == UPPERBOUND:
                    beta = min(beta, tt_entry.score)  # search failed low last time -- tighten beta
                if alpha >= beta:
                    return tt_entry.score  # window collapsed, no need to search further

        in_check = board.is_check()

        if depth <= 0:
            # Depth exhausted: hand off to quiescence search rather than
            # returning evaluate() directly, so we don't stop mid-capture.
            return self.quiescence(board, alpha, beta)

        # --- null-move pruning -------------------------------------------------
        # Idea: give the side to move a free "pass" (skip their turn) and
        # search at reduced depth. If they're still doing fine (score >=
        # beta) even after skipping a move, the real position is probably
        # even better for them, so we can prune here without a full search.
        # Skipped in check (a null move would be illegal) and in endgames
        # with only pawns left (null-move reasoning breaks down there).
        if (allow_null and not in_check and depth >= 3
                and _has_non_pawn_material(board, board.turn)):
            board.push(chess.Move.null())
            score = -self.negamax(board, depth - 1 - 2, -beta, -beta + 1, ply + 1, allow_null=False)
            board.pop()
            if self._time_up():
                return alpha
            if score >= beta:
                return beta

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            if in_check:
                return -MATE_SCORE + ply  # checkmated; prefer the *longest* mate for the loser
            return 0  # stalemate

        # check extension: search one ply deeper when in check
        extension = 1 if in_check else 0

        ordered = self.order_moves(board, legal_moves, tt_move, ply)
        best_score = -MATE_SCORE - 1
        best_move = None

        for i, move in enumerate(ordered):
            board.push(move)
            gives_check_now = board.is_check()

            # late move reduction: reduce depth for quiet, late moves
            reduction = 0
            if (extension == 0 and depth >= 3 and i >= 4
                    and not gives_check_now and not board.is_capture(move)
                    and not move.promotion):
                reduction = 1

            full_depth = depth - 1 + extension

            if i == 0:
                # principal variation move: full window, full depth
                score = -self.negamax(board, full_depth, -beta, -alpha, ply + 1)
            else:
                # principal variation search: try a cheap null-window probe
                # first (optionally at reduced depth); only pay for a full
                # re-search if the probe suggests this move might be better
                # than what we already have.
                score = -self.negamax(board, full_depth - reduction,
                                       -alpha - 1, -alpha, ply + 1)
                if reduction and score > alpha:
                    score = -self.negamax(board, full_depth, -alpha - 1, -alpha, ply + 1)
                if score > alpha and score < beta:
                    score = -self.negamax(board, full_depth, -beta, -alpha, ply + 1)

            board.pop()

            if self._time_up():
                return alpha

            if score > best_score:
                best_score = score
                best_move = move
            if best_score > alpha:
                alpha = best_score  # tighten the window -- future sibling moves get pruned harder
            if alpha >= beta:
                # Beta cutoff: this move is so good the opponent would never
                # let us reach it, so the rest of the sibling moves don't
                # need to be searched at all. Remember this move as a
                # "killer" for this ply (quiet moves that cause cutoffs
                # tend to do so again in sibling positions) and boost its
                # history score, both of which feed move ordering next time.
                if not board.is_capture(move):
                    self.killers[ply][1] = self.killers[ply][0]
                    self.killers[ply][0] = move
                    self.history[(move.from_square, move.to_square)] = (
                        self.history.get((move.from_square, move.to_square), 0) + depth * depth
                    )
                break

            if ply == 0:
                self.best_move_root = best_move  # keep the driver's "best so far" up to date

        # --- store in transposition table --------------------------------------
        # Classify what we actually learned about this node: an EXACT score
        # if some move's value landed strictly inside (alpha, beta); an
        # UPPERBOUND if nothing beat alpha (the true score is <= best_score);
        # or a LOWERBOUND if we cut off on a beta failure (true score >=
        # best_score). Later searches use this to decide whether the stored
        # score is precise enough to trust outright.
        flag = EXACT
        if best_score <= alpha_orig:
            flag = UPPERBOUND
        elif best_score >= beta:
            flag = LOWERBOUND
        if len(self.tt) < self.max_tt_entries:
            self.tt[key] = TTEntry(depth, best_score, flag, best_move)

        if ply == 0 and best_move is not None:
            self.best_move_root = best_move

        return best_score

    # -------------------------------------------------------------- driver
    def search(self, board: chess.Board, max_depth: int = 64,
               movetime: float = None, verbose: bool = True) -> tuple[chess.Move, int, int, float]:
        """Iterative deepening. Returns (best_move, score_cp, nodes, seconds)."""
        self.nodes = 0
        self.start_time = time.time()
        self.time_limit = movetime
        self.stop_search = False
        self.best_move_root = None
        self.killers = [[None, None] for _ in range(128)]

        best_move = None
        best_score = 0
        last_iter_time = 0.0

        for depth in range(1, max_depth + 1):
            iter_start = time.time()
            score = self.negamax(board, depth, -MATE_SCORE - 1, MATE_SCORE + 1, 0)
            elapsed = time.time() - self.start_time

            if self.stop_search and depth > 1:
                break  # this depth's result may be incomplete/unreliable; keep the previous one

            if self.best_move_root is not None:
                best_move = self.best_move_root
                best_score = score

            last_iter_time = time.time() - iter_start

            if verbose:
                print(f"  depth {depth:2d}  score {score:+6d}  nodes {self.nodes:>9,}  "
                      f"time {elapsed:6.2f}s  pv {best_move}", file=sys.stderr)

            if abs(score) > MATE_SCORE - 1000:
                break  # found a forced mate, no need to search deeper

            if self.time_limit is not None:
                # Each depth typically costs several times more than the
                # last (branching factor after pruning is usually ~3-5x).
                # Stop *before* starting an iteration we can't finish,
                # rather than starting it and cutting it off mid-search.
                projected_next = last_iter_time * 4
                if elapsed + projected_next > self.time_limit:
                    break

        elapsed = time.time() - self.start_time
        if best_move is None and list(board.legal_moves):
            best_move = list(board.legal_moves)[0]
        return best_move, best_score, self.nodes, elapsed


def _has_non_pawn_material(board: chess.Board, color: bool) -> bool:
    for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        if board.pieces(pt, color):
            return True
    return False


# =============================================================================
# 2b. PARALLEL SEARCH: use every CPU core, not just one.
# =============================================================================
# Python's GIL means *threads* can't run Python bytecode on more than one
# core at a time -- so real parallelism here means separate OS processes.
# The strategy is "root splitting": each of the legal moves from the root
# position is handed to a worker process, which searches that resulting
# position on its own. Each worker keeps its own persistent Engine (and
# therefore its own transposition table) alive for the lifetime of the
# pool, so later searches in the same game benefit from earlier work too.
#
# This trades away some of the alpha-beta pruning you'd get from searching
# moves in strict sequence with a shared, continuously-tightening window
# (workers don't see each other's bounds) -- but on a multi-core machine
# the extra raw throughput from using every core more than makes up for it
# in wall-clock terms, which is what actually matters when playing a game.

_worker_engine: "Engine | None" = None


def _init_worker():
    global _worker_engine
    _worker_engine = Engine()


def _worker_search_move(fen: str, move_uci: str, depth: int) -> tuple[str, int]:
    """Run in a worker process: search the position after playing one
    specific root move, to a fixed depth, and return its score from the
    root side-to-move's perspective."""
    global _worker_engine
    board = chess.Board(fen)
    move = chess.Move.from_uci(move_uci)
    board.push(move)
    score = -_worker_engine.negamax(board, depth - 1, -MATE_SCORE - 1, MATE_SCORE + 1, 1)
    return move_uci, score


class ParallelEngine:
    """Same search as Engine, but splits each depth's root moves across a
    persistent pool of worker processes to use every CPU core."""

    def __init__(self, num_workers: int = None):
        self.num_workers = num_workers or max(1, os.cpu_count() or 1)
        self.pool = ProcessPoolExecutor(max_workers=self.num_workers, initializer=_init_worker)

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)

    def search(self, board: chess.Board, max_depth: int = 64,
               movetime: float = None, verbose: bool = True) -> tuple[chess.Move, int, int, float]:
        start = time.time()
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return None, 0, 0, 0.0
        if len(legal_moves) == 1:
            return legal_moves[0], 0, 0, time.time() - start

        fen = board.fen()
        best_move = legal_moves[0]
        best_score = 0
        last_iter_time = 0.0

        for depth in range(1, max_depth + 1):
            iter_start = time.time()
            remaining = None
            if movetime is not None:
                remaining = max(0.05, movetime - (time.time() - start))

            futures = {self.pool.submit(_worker_search_move, fen, m.uci(), depth): m
                       for m in legal_moves}
            done, not_done = wait(futures.keys(), timeout=remaining)

            if not done:
                break  # nothing finished in time; keep the previous depth's move

            results = []
            for fut in done:
                try:
                    move_uci, score = fut.result()
                    results.append((score, move_uci))
                except Exception:
                    pass
            for fut in not_done:
                fut.cancel()

            if not results:
                break

            results.sort(key=lambda r: r[0], reverse=True)
            depth_score, depth_move_uci = results[0]

            if not_done:
                # Didn't finish every root move at this depth in time --
                # only trust it if we don't have a result from a
                # completed shallower depth already.
                if best_move is None:
                    best_score, best_move = depth_score, chess.Move.from_uci(depth_move_uci)
                break

            best_score, best_move = depth_score, chess.Move.from_uci(depth_move_uci)
            elapsed = time.time() - start
            last_iter_time = time.time() - iter_start

            if verbose:
                print(f"  depth {depth:2d}  score {best_score:+6d}  time {elapsed:6.2f}s  "
                      f"pv {best_move}  [{self.num_workers} workers]", file=sys.stderr)

            if abs(best_score) > MATE_SCORE - 1000:
                break
            if movetime is not None and elapsed + last_iter_time * 3 > movetime:
                break

        elapsed = time.time() - start
        return best_move, best_score, 0, elapsed


# =============================================================================
# 2c. DIFFICULTY LADDER: five opponents of increasing strength.
# =============================================================================
# Each entry maps a named opponent to concrete search settings. "threads"
# uses the ParallelEngine (root-split across CPU cores) instead of the
# single-process Engine -- real multi-core strength, not just a bigger
# number. 0 means "use every core available".

DIFFICULTY_LADDER = [
    {
        "name": "Wraith",
        "epithet": "A flicker of malice. Barely holds its shape.",
        "stars": 1,
        "depth": 3,
        "movetime_ms": 400,
        "threads": 1,
    },
    {
        "name": "Banshee",
        "epithet": "Her scream is a warning. Few hear it twice.",
        "stars": 2,
        "depth": 4,
        "movetime_ms": 1200,
        "threads": 1,
    },
    {
        "name": "Grendel",
        "epithet": "Twelve winters of ruin, condensed onto sixty-four squares.",
        "stars": 3,
        "depth": 6,
        "movetime_ms": 3000,
        "threads": 1,
    },
    {
        "name": "Leviathan",
        "epithet": "An ancient depth no mortal search has ever plumbed.",
        "stars": 4,
        "depth": 8,
        "movetime_ms": 7000,
        "threads": 2,
    },
    {
        "name": "AIBEL",
        "epithet": "No myth, no monster \u2014 just chess without a single mistake.",
        "stars": 5,
        "depth": 64,
        "movetime_ms": 15000,
        "threads": 0,  # auto: use every core
    },
]


def make_engine_for_bot(bot: dict):
    """Build the right Engine/ParallelEngine for a DIFFICULTY_LADDER entry."""
    threads = bot["threads"]
    if threads == 0:
        threads = os.cpu_count() or 1
    if threads <= 1:
        return Engine()
    return ParallelEngine(threads)


# =============================================================================
# 3. CLI: play a game in the terminal, or run a search benchmark.
# =============================================================================

def print_board(board: chess.Board):
    print()
    print(board.unicode(borders=True, empty_square="."))
    print()


def play(color: str, bot: dict):
    board = chess.Board()
    engine = make_engine_for_bot(bot)
    human_color = chess.WHITE if color == "white" else chess.BLACK
    movetime = bot["movetime_ms"] / 1000.0
    depth = bot["depth"]

    try:
        stars = "\u2605" * bot["stars"] + "\u2606" * (5 - bot["stars"])
        print(f"\nYour opponent: {bot['name']}  {stars}")
        print(f"  \"{bot['epithet']}\"\n")
        print_board(board)
        while not board.is_game_over():
            if board.turn == human_color:
                move = None
                while move is None:
                    user_input = input(f"Your move ({'White' if human_color else 'Black'}), "
                                        f"e.g. e2e4 or e4: ").strip()
                    if user_input.lower() in ("quit", "exit"):
                        return
                    try:
                        move = board.parse_san(user_input)
                    except ValueError:
                        try:
                            move = chess.Move.from_uci(user_input)
                            if move not in board.legal_moves:
                                print("Illegal move.")
                                move = None
                        except ValueError:
                            print("Could not parse that move, try again (SAN like 'Nf3' or UCI like 'g1f3').")
                board.push(move)
            else:
                print(f"{bot['name']} is thinking...")
                best_move, score, nodes, elapsed = engine.search(
                    board, max_depth=depth, movetime=movetime)
                board.push(best_move)
                nps_text = f"{nodes:,} nodes in {elapsed:.2f}s, {nodes/max(elapsed, 1e-6):,.0f} nps" \
                    if nodes else f"{elapsed:.2f}s"
                print(f"{bot['name']} plays {best_move.uci()}  (eval {score/100:+.2f}, {nps_text})")
            print_board(board)

        print("Game over:", board.result(), "-", _outcome_text(board))
    finally:
        if isinstance(engine, ParallelEngine):
            engine.close()


def _outcome_text(board: chess.Board) -> str:
    if board.is_checkmate():
        return "checkmate"
    if board.is_stalemate():
        return "stalemate"
    if board.is_insufficient_material():
        return "insufficient material"
    if board.is_fifty_moves():
        return "fifty-move rule"
    if board.is_repetition():
        return "threefold repetition"
    return "draw"


def benchmark(depth: int, threads: int = 1):
    board = chess.Board()
    engine = Engine() if threads <= 1 else ParallelEngine(threads)
    print(f"Benchmarking search to depth {depth} from the starting position "
          f"({threads} worker{'s' if threads != 1 else ''})...\n")
    try:
        best_move, score, nodes, elapsed = engine.search(board, max_depth=depth)
    finally:
        if isinstance(engine, ParallelEngine):
            engine.close()
    print(f"\nBest move: {best_move.uci()}   Eval: {score/100:+.2f}")
    if nodes:
        print(f"Nodes searched: {nodes:,}")
        print(f"Nodes/sec: {nodes/max(elapsed, 1e-6):,.0f}")
    print(f"Time: {elapsed:.2f}s")


def main():
    parser = argparse.ArgumentParser(description="A from-scratch chess engine.")
    parser.add_argument("--color", choices=["white", "black"], default="white",
                         help="which side you play as")
    parser.add_argument("--bot", default="Grendel",
                         help="opponent from the difficulty ladder: "
                              + ", ".join(b["name"] for b in DIFFICULTY_LADDER)
                              + " (default Grendel). Case-insensitive.")
    parser.add_argument("--list-bots", action="store_true",
                         help="list the five opponents and exit")
    parser.add_argument("--depth", type=int, default=None,
                         help="override the selected bot's max search depth")
    parser.add_argument("--movetime", type=int, default=None,
                         help="override the selected bot's per-move time budget (ms)")
    parser.add_argument("--threads", type=int, default=None,
                         help="override the selected bot's worker-process count "
                              "(0 = use every CPU core)")
    parser.add_argument("--benchmark", action="store_true",
                         help="run a node-count / speed benchmark instead of playing")
    args = parser.parse_args()

    if args.list_bots:
        print("The Difficulty Ladder\n")
        for b in DIFFICULTY_LADDER:
            stars = "\u2605" * b["stars"] + "\u2606" * (5 - b["stars"])
            print(f"  {b['name']:<10} {stars}  \"{b['epithet']}\"")
        return

    bot = next((b for b in DIFFICULTY_LADDER if b["name"].lower() == args.bot.lower()), None)
    if bot is None:
        names = ", ".join(b["name"] for b in DIFFICULTY_LADDER)
        print(f"Unknown bot '{args.bot}'. Choose from: {names}")
        return
    if args.depth is not None:
        bot = {**bot, "depth": args.depth}
    if args.movetime is not None:
        bot = {**bot, "movetime_ms": args.movetime}
    if args.threads is not None:
        bot = {**bot, "threads": args.threads}

    if args.benchmark:
        threads = bot["threads"] or (os.cpu_count() or 1)
        benchmark(bot["depth"], threads)
    else:
        play(args.color, bot)


if __name__ == "__main__":
    main()
