"""
A desktop GUI for chess_engine.py, built with pygame.

Pick an opponent from the difficulty ladder, pick a side, and play --
click a piece, then click a destination square. The engine thinks in a
background thread so the window never freezes, and the hardest opponent
(AIBEL) uses every CPU core on your machine via real multi-process search.

Install:
    pip install python-chess pygame

Run:
    python3 chess_gui.py
"""

import os
import queue
import sys
import threading
import time

import chess
import pygame

import chess_engine as ce

# =============================================================================
# Layout & theme
# =============================================================================
# All the pixel positions the board/panel are built from, plus every color
# used on screen. Keeping them here as named constants (instead of scattered
# numbers in the drawing code) is what makes it easy to re-theme the whole
# app by editing a handful of lines.

SQUARE = 72                       # size of one board square, in pixels
BOARD_SIZE = SQUARE * 8           # the board is always 8x8
BOARD_X, BOARD_Y = 56, 108        # top-left corner of the board on screen

PANEL_X = BOARD_X + BOARD_SIZE + 48   # side panel starts just right of the board
PANEL_W = 380
WINDOW_W = PANEL_X + PANEL_W + 48
WINDOW_H = BOARD_Y + BOARD_SIZE + 56

FPS = 60

# How long (in seconds) to pause and show "X played ..." after any move,
# before the next thing happens (the engine starting to think, or your
# clicks being accepted again). Purely cosmetic -- gives you a beat to
# actually see what just happened instead of pieces snapping around.
MOVE_DELAY = 0.6

BG = (20, 19, 17)                 # window background, outside the panel/board
PANEL_BG = (29, 28, 25)           # side panel background
PANEL_BORDER = (52, 49, 43)

# Board squares: grey + brown, a lower-contrast combo that's easier on the
# eyes for long sessions than the usual stark black/white board.
LIGHT_SQ = (192, 190, 184)            # grey
DARK_SQ = (122, 84, 58)               # brown
LIGHT_SQ_LASTMOVE = (222, 196, 128)   # last-moved squares get a gold tint...
DARK_SQ_LASTMOVE = (150, 113, 43)     # ...so they stay visible on both colors

GOLD = (201, 162, 57)
GOLD_DIM = (120, 98, 42)
CHECK_RED = (176, 58, 52)

TEXT = (238, 233, 220)
TEXT_MUTED = (150, 144, 130)
TEXT_FAINT = (95, 91, 82)

# Piece colors: true white and true black fills, each with an outline in
# the opposite tone so the piece still reads clearly no matter which square
# color (or panel background) it's sitting on -- see _blit_outlined_glyph.
WHITE_FILL = (255, 255, 255)
WHITE_OUTLINE = (20, 20, 18)
BLACK_FILL = (0, 0, 0)
BLACK_OUTLINE = (222, 212, 188)

PIECE_GLYPH = {
    (chess.PAWN, chess.WHITE): "\u2659", (chess.KNIGHT, chess.WHITE): "\u2658",
    (chess.BISHOP, chess.WHITE): "\u2657", (chess.ROOK, chess.WHITE): "\u2656",
    (chess.QUEEN, chess.WHITE): "\u2655", (chess.KING, chess.WHITE): "\u2654",
    (chess.PAWN, chess.BLACK): "\u265F", (chess.KNIGHT, chess.BLACK): "\u265E",
    (chess.BISHOP, chess.BLACK): "\u265D", (chess.ROOK, chess.BLACK): "\u265C",
    (chess.QUEEN, chess.BLACK): "\u265B", (chess.KING, chess.BLACK): "\u265A",
}

PROMOTION_CHOICES = [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]


def _font(name, size, bold=False, italic=False):
    f = pygame.font.SysFont(name, size, bold=bold, italic=italic)
    return f


# =============================================================================
# App
# =============================================================================

class App:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("The Difficulty Ladder — a chess engine")
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        self.clock = pygame.time.Clock()

        self.f_title = _font("dejavuserif", 42, bold=True)
        self.f_subtitle = _font("dejavuserif", 17, italic=True)
        self.f_body = _font("dejavusans", 18)
        self.f_small = _font("dejavusans", 14)
        self.f_mono = _font("dejavusansmono", 15)
        self.f_stars = _font("dejavusans", 18)
        self.f_piece = _font("dejavusans", int(SQUARE * 0.74))
        self.f_promo_piece = _font("dejavusans", 54)
        self.f_badge = _font("dejavuserif", 30, bold=True)
        self.f_result = _font("dejavuserif", 34, bold=True)
        self.f_coord = _font("dejavusansmono", 13)
        self.f_card_name = _font("dejavuserif", 26, bold=True)

        self._glyph_font_cache = {}

        self.state = "menu"  # menu -> color -> game
        self.selected_bot = None
        self.human_color = chess.WHITE
        self.flipped = False

        self.board = None
        self.engine = None
        self.engine_queue = queue.Queue()
        self.thinking = False
        self.engine_thread = None

        # Move-pause bookkeeping: after any move lands, we wait MOVE_DELAY
        # seconds (showing an announcement like "You played e4") before the
        # next thing happens -- see update() and MOVE_DELAY above.
        self.next_action_time = 0.0
        self.pending_engine_move = False

        self.selected_square = None
        self.legal_targets = []
        self.last_move = None
        self.move_san_history = []  # list of (white_san, black_san_or_None)
        self.pending_promotion = None  # (from_sq, to_sq)
        self.last_eval_cp = 0
        self.game_over_text = None
        self.status_text = ""
        self.scroll_offset = 0

        self.menu_card_rects = []
        self.running = True

    # ------------------------------------------------------------- lifecycle
    def run(self):
        while self.running:
            for event in pygame.event.get():
                self.handle_event(event)
            self.update()
            self.draw()
            pygame.display.flip()
            self.clock.tick(FPS)
        self._cleanup_engine()
        pygame.quit()

    def _cleanup_engine(self):
        if isinstance(self.engine, ce.ParallelEngine):
            self.engine.close()
        self.engine = None

    # ------------------------------------------------------------- events
    def handle_event(self, event):
        if event.type == pygame.QUIT:
            self.running = False
            return

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            pos = event.pos
            if self.state == "menu":
                self._handle_menu_click(pos)
            elif self.state == "color":
                self._handle_color_click(pos)
            elif self.state == "game":
                if self.pending_promotion is not None:
                    self._handle_promotion_click(pos)
                elif self.game_over_text is not None:
                    self._handle_gameover_click(pos)
                else:
                    self._handle_game_click(pos)

        if event.type == pygame.MOUSEWHEEL and self.state == "game":
            self.scroll_offset = max(0, self.scroll_offset - event.y)

    def _handle_menu_click(self, pos):
        for rect, bot in self.menu_card_rects:
            if rect.collidepoint(pos):
                self.selected_bot = bot
                self.state = "color"
                return

    def _handle_color_click(self, pos):
        if self.back_button_rect.collidepoint(pos):
            self.state = "menu"
            return
        if self.white_button_rect.collidepoint(pos):
            self._start_game(chess.WHITE)
        elif self.black_button_rect.collidepoint(pos):
            self._start_game(chess.BLACK)

    def _handle_gameover_click(self, pos):
        if self.playagain_button_rect.collidepoint(pos):
            self._start_game(self.human_color)
        elif self.menu_button_rect.collidepoint(pos):
            self._cleanup_engine()
            self.state = "menu"

    def _handle_game_click(self, pos):
        if self.menu_icon_rect.collidepoint(pos):
            self._cleanup_engine()
            self.state = "menu"
            return
        if self.flip_icon_rect.collidepoint(pos):
            self.flipped = not self.flipped
            return
        if self.resign_button_rect.collidepoint(pos):
            self.game_over_text = f"You resigned. {self.selected_bot['name']} wins."
            return

        # Ignore board clicks while we're still showing "X played ..." from
        # the last move -- keeps a move from being made mid-announcement.
        if time.time() < self.next_action_time:
            return
        if self.thinking or self.board.turn != self.human_color:
            return
        if not (BOARD_X <= pos[0] < BOARD_X + BOARD_SIZE
                and BOARD_Y <= pos[1] < BOARD_Y + BOARD_SIZE):
            return

        square = self._screen_to_square(pos)

        # This is a small click-to-move state machine, driven entirely by
        # self.selected_square:
        #   1. Nothing selected yet -> select the clicked square if it has
        #      one of your own pieces on it (and compute where it can go).
        #   2. Something selected, and you click it again -> deselect.
        #   3. Something selected, and you click another one of your own
        #      pieces -> switch the selection to that piece instead.
        #   4. Something selected, and you click a highlighted legal
        #      target -> make the move (routing through the promotion
        #      popup first if needed).
        #   5. Anything else (an empty square or an opponent's piece that
        #      isn't a legal capture) -> the click is simply ignored.
        if self.selected_square is None:
            piece = self.board.piece_at(square)
            if piece and piece.color == self.human_color:
                self.selected_square = square
                self.legal_targets = [m.to_square for m in self.board.legal_moves
                                       if m.from_square == square]
            return

        if square == self.selected_square:
            self.selected_square = None
            self.legal_targets = []
            return

        piece = self.board.piece_at(square)
        if piece and piece.color == self.human_color:
            self.selected_square = square
            self.legal_targets = [m.to_square for m in self.board.legal_moves
                                   if m.from_square == square]
            return

        if square in self.legal_targets:
            # A pawn reaching the back rank has four legal moves that share
            # this same from/to pair, one per promotion piece -- if any of
            # them exist, we need to ask which one before actually moving.
            is_promotion = any(
                m.from_square == self.selected_square and m.to_square == square
                and m.promotion is not None
                for m in self.board.legal_moves
            )
            if is_promotion:
                self.pending_promotion = (self.selected_square, square)
            else:
                self._push_human_move(chess.Move(self.selected_square, square))
            self.selected_square = None
            self.legal_targets = []

    def _handle_promotion_click(self, pos):
        for i, rect in enumerate(self.promo_rects):
            if rect.collidepoint(pos):
                from_sq, to_sq = self.pending_promotion
                move = chess.Move(from_sq, to_sq, promotion=PROMOTION_CHOICES[i])
                self.pending_promotion = None
                self._push_human_move(move)
                return

    # ------------------------------------------------------------- game logic
    def _start_game(self, human_color):
        self._cleanup_engine()
        self.board = chess.Board()
        self.engine = ce.make_engine_for_bot(self.selected_bot)
        self.human_color = human_color
        self.flipped = (human_color == chess.BLACK)
        self.selected_square = None
        self.legal_targets = []
        self.last_move = None
        self.move_san_history = []
        self.pending_promotion = None
        self.last_eval_cp = 0
        self.game_over_text = None
        self.scroll_offset = 0
        self.state = "game"
        self.next_action_time = 0.0
        self.pending_engine_move = False
        if self.board.turn != self.human_color:
            self._start_engine_thinking()

    def _push_human_move(self, move):
        # Get the algebraic notation *before* pushing -- SAN needs the
        # pre-move board to disambiguate correctly (e.g. "Nbd2" vs "Nd2").
        san = self.board.san(move)
        self._record_san(san)
        self.board.push(move)
        self.last_move = move
        self.last_eval_cp = ce.evaluate(self.board)  # quick static eval for the eval bar
        self.status_text = f"You played {san}"
        self.next_action_time = time.time() + MOVE_DELAY
        if self._check_game_over():
            return
        # Don't start the engine yet -- update() will do that once the
        # announcement pause above has elapsed.
        self.pending_engine_move = True

    def _record_san(self, san):
        if self.board.turn == chess.WHITE:
            self.move_san_history.append([san, None])
        else:
            if self.move_san_history:
                self.move_san_history[-1][1] = san
            else:
                self.move_san_history.append([None, san])

    def _check_game_over(self):
        if not self.board.is_game_over():
            return False
        if self.board.is_checkmate():
            winner = "You" if self.board.turn != self.human_color else self.selected_bot["name"]
            self.game_over_text = f"Checkmate — {winner} win{'s' if winner != 'You' else ''}!"
        else:
            reasons = {
                "stalemate": self.board.is_stalemate(),
                "insufficient material": self.board.is_insufficient_material(),
                "the fifty-move rule": self.board.is_fifty_moves(),
                "threefold repetition": self.board.is_repetition(),
            }
            reason = next((k for k, v in reasons.items() if v), "a draw")
            self.game_over_text = f"Draw ({reason})"
        return True

    def _start_engine_thinking(self):
        # Runs the search on a background thread so the pygame event loop
        # (and window redraw) never blocks on it. board.copy() matters here:
        # the worker thread will read this board while the main thread might
        # keep going, so it needs its own snapshot rather than a shared
        # reference to self.board.
        self.thinking = True
        self.status_text = f"{self.selected_bot['name']} is thinking..."
        board_copy = self.board.copy()
        bot = self.selected_bot
        self.engine_thread = threading.Thread(
            target=self._engine_worker, args=(board_copy, bot), daemon=True)
        self.engine_thread.start()

    def _engine_worker(self, board_copy, bot):
        # Runs on the background thread. Never touches self.board or any
        # pygame/UI state directly -- it only computes a move and hands the
        # result back through the thread-safe queue for the main loop
        # (update(), below) to apply on its own turn.
        try:
            move, score, nodes, elapsed = self.engine.search(
                board_copy, max_depth=bot["depth"],
                movetime=bot["movetime_ms"] / 1000, verbose=False)
        except Exception as exc:  # pragma: no cover - defensive
            self.engine_queue.put(("error", exc))
            return
        self.engine_queue.put(("move", move, score, nodes, elapsed))

    def update(self):
        """Called once per frame from run(). Polls the engine's result
        queue and drives the "announce the move, then pause" flow described
        by MOVE_DELAY above -- everything here is non-blocking so the
        window keeps redrawing at a steady frame rate no matter how long
        the engine takes to think."""
        if self.state != "game":
            return
        now = time.time()

        # If the engine's search has finished, apply its move and start a
        # pause so its move is visible before anything else happens.
        if self.thinking:
            try:
                result = self.engine_queue.get_nowait()
            except queue.Empty:
                return  # still searching -- nothing to do this frame

            self.thinking = False
            if self.game_over_text is not None:
                return  # the human resigned while this search was still running
            if result[0] == "error":
                self.status_text = "Engine error — see terminal."
                print(result[1], file=sys.stderr)
                return

            _, move, score, nodes, elapsed = result
            san = self.board.san(move)
            self._record_san(san)
            self.board.push(move)
            self.last_move = move
            # score is from the engine's own side-to-move perspective; convert
            # to a White-relative number for the eval bar.
            engine_color = not self.human_color
            self.last_eval_cp = score if engine_color == chess.WHITE else -score
            self.status_text = f"{self.selected_bot['name']} played {san}"
            self.next_action_time = now + MOVE_DELAY
            self._check_game_over()
            return

        # Not thinking: if a human move is waiting for its pause to finish
        # before the engine gets to respond, check whether it's time yet.
        if self.pending_engine_move and now >= self.next_action_time:
            self.pending_engine_move = False
            self._start_engine_thinking()

    # ------------------------------------------------------------- coords
    # The board array is always indexed a1..h8 in chess terms, but which
    # *screen* corner that starts from depends on whether the board is
    # flipped (i.e. whether you're playing Black). These two functions are
    # the single source of truth for that mapping -- every place that needs
    # to go from a mouse click to a chess square, or from a chess square to
    # a pixel position, goes through one of them.
    def _screen_to_square(self, pos):
        col = (pos[0] - BOARD_X) // SQUARE
        row = (pos[1] - BOARD_Y) // SQUARE
        if self.flipped:
            file_, rank = 7 - col, row
        else:
            file_, rank = col, 7 - row
        return chess.square(file_, rank)

    def _square_to_screen(self, square):
        file_ = chess.square_file(square)
        rank = chess.square_rank(square)
        if self.flipped:
            col, row = 7 - file_, rank
        else:
            col, row = file_, 7 - rank
        return BOARD_X + col * SQUARE, BOARD_Y + row * SQUARE

    # ------------------------------------------------------------- drawing
    def draw(self):
        self.screen.fill(BG)
        if self.state == "menu":
            self.draw_menu()
        elif self.state == "color":
            self.draw_color_select()
        elif self.state == "game":
            self.draw_game()

    def draw_menu(self):
        title = self.f_title.render("Choose Your Opponent", True, TEXT)
        self.screen.blit(title, (56, 44))
        sub = self.f_body.render("Five foes. Increasing malice. One of them is you.",
                                  True, TEXT_MUTED)
        self.screen.blit(sub, (58, 96))

        self.menu_card_rects = []
        card_x, card_w = 56, WINDOW_W - 112
        card_h = 96
        gap = 14
        y = 140
        mouse_pos = pygame.mouse.get_pos()

        for bot in ce.DIFFICULTY_LADDER:
            rect = pygame.Rect(card_x, y, card_w, card_h)
            hovered = rect.collidepoint(mouse_pos)
            self._draw_card(rect, bot, hovered)
            self.menu_card_rects.append((rect, bot))
            y += card_h + gap

    def _draw_card(self, rect, bot, hovered):
        bg = (37, 35, 31) if hovered else PANEL_BG
        border = GOLD if hovered else PANEL_BORDER
        pygame.draw.rect(self.screen, bg, rect, border_radius=10)
        pygame.draw.rect(self.screen, border, rect, width=2, border_radius=10)

        # badge: monogram circle, sized/colored by difficulty tier
        cx, cy = rect.x + 56, rect.centery
        tier_color = tuple(int(60 + 34 * bot["stars"] * c) for c in (1, 0.78, 0.15))
        tier_color = tuple(min(255, c) for c in tier_color)
        pygame.draw.circle(self.screen, tier_color, (cx, cy), 34)
        pygame.draw.circle(self.screen, (20, 19, 17), (cx, cy), 34, width=2)
        letter = self.f_badge.render(bot["name"][0], True, (20, 19, 17))
        self.screen.blit(letter, letter.get_rect(center=(cx, cy)))

        name = self.f_body.render(bot["name"], True, TEXT)
        name = self.f_card_name.render(bot["name"], True, GOLD if bot["stars"] == 5 else TEXT)
        self.screen.blit(name, (rect.x + 110, rect.y + 14))

        stars = "\u2605" * bot["stars"] + "\u2606" * (5 - bot["stars"])
        stars_surf = self.f_stars.render(stars, True, GOLD)
        self.screen.blit(stars_surf, (rect.x + 110, rect.y + 46))

        epithet = self.f_subtitle.render(f'"{bot["epithet"]}"', True, TEXT_MUTED)
        self.screen.blit(epithet, (rect.x + 110, rect.y + 70))

    def draw_color_select(self):
        bot = self.selected_bot
        title = self.f_title.render(f"Facing {bot['name']}", True, TEXT)
        self.screen.blit(title, (56, 60))
        stars = "\u2605" * bot["stars"] + "\u2606" * (5 - bot["stars"])
        self.screen.blit(self.f_stars.render(stars, True, GOLD), (58, 112))
        epithet = self.f_subtitle.render(f'"{bot["epithet"]}"', True, TEXT_MUTED)
        self.screen.blit(epithet, (58, 142))

        prompt = self.f_body.render("Choose your side:", True, TEXT)
        self.screen.blit(prompt, (58, 210))

        btn_w, btn_h, gap = 260, 140, 30
        y = 250
        self.white_button_rect = pygame.Rect(58, y, btn_w, btn_h)
        self.black_button_rect = pygame.Rect(58 + btn_w + gap, y, btn_w, btn_h)
        self._draw_side_button(self.white_button_rect, chess.WHITE, "Play as White")
        self._draw_side_button(self.black_button_rect, chess.BLACK, "Play as Black")

        self.back_button_rect = pygame.Rect(58, WINDOW_H - 64, 100, 36)
        pygame.draw.rect(self.screen, PANEL_BG, self.back_button_rect, border_radius=6)
        pygame.draw.rect(self.screen, PANEL_BORDER, self.back_button_rect, width=1, border_radius=6)
        back_text = self.f_small.render("\u2190 Back", True, TEXT_MUTED)
        self.screen.blit(back_text, back_text.get_rect(center=self.back_button_rect.center))

    def _draw_side_button(self, rect, color, label):
        mouse_pos = pygame.mouse.get_pos()
        hovered = rect.collidepoint(mouse_pos)
        bg = (37, 35, 31) if hovered else PANEL_BG
        border = GOLD if hovered else PANEL_BORDER
        pygame.draw.rect(self.screen, bg, rect, border_radius=10)
        pygame.draw.rect(self.screen, border, rect, width=2, border_radius=10)
        glyph = PIECE_GLYPH[(chess.KING, color)]
        fill = WHITE_FILL if color == chess.WHITE else BLACK_FILL
        outline = WHITE_OUTLINE if color == chess.WHITE else BLACK_OUTLINE
        gsurf_big = self._get_glyph_font(56).render(glyph, True, fill)
        grect = gsurf_big.get_rect(center=(rect.centerx, rect.y + 50))
        self._blit_outlined_glyph(glyph, 56, fill, outline, grect.topleft)
        label_surf = self.f_body.render(label, True, TEXT)
        self.screen.blit(label_surf, label_surf.get_rect(center=(rect.centerx, rect.y + 110)))

    def draw_game(self):
        bot = self.selected_bot

        # top bar
        self.menu_icon_rect = pygame.Rect(WINDOW_W - 96, 24, 30, 30)
        self._draw_icon_button(self.menu_icon_rect, "\u2630")
        self.flip_icon_rect = pygame.Rect(WINDOW_W - 56, 24, 30, 30)
        self._draw_icon_button(self.flip_icon_rect, "\u21C4")

        name_surf = self.f_card_name.render(bot["name"], True, GOLD)
        self.screen.blit(name_surf, (BOARD_X, 18))
        stars = "\u2605" * bot["stars"] + "\u2606" * (5 - bot["stars"])
        self.screen.blit(self.f_small.render(stars, True, GOLD), (BOARD_X, 50))

        status_color = TEXT if not self.thinking else GOLD
        # Once the post-move pause has elapsed and it's the human's turn,
        # switch the announcement text over to a plain "Your move" prompt.
        if (not self.thinking and time.time() >= self.next_action_time
                and self.game_over_text is None and self.board.turn == self.human_color):
            status = "Your move"
        else:
            status = self.status_text
        status_surf = self.f_body.render(status, True, status_color)
        self.screen.blit(status_surf, (BOARD_X, 76))

        self._draw_board()
        self._draw_side_panel()

        if self.pending_promotion is not None:
            self._draw_promotion_popup()
        if self.game_over_text is not None:
            self._draw_gameover_overlay()

    def _draw_icon_button(self, rect, glyph):
        mouse_pos = pygame.mouse.get_pos()
        hovered = rect.collidepoint(mouse_pos)
        color = GOLD if hovered else TEXT_MUTED
        surf = self.f_body.render(glyph, True, color)
        self.screen.blit(surf, surf.get_rect(center=rect.center))

    def _draw_board(self):
        in_check_sq = None
        if self.board.is_check():
            in_check_sq = self.board.king(self.board.turn)

        for square in chess.SQUARES:
            x, y = self._square_to_screen(square)
            file_, rank = chess.square_file(square), chess.square_rank(square)
            is_light = (file_ + rank) % 2 == 1
            is_last = self.last_move is not None and square in (
                self.last_move.from_square, self.last_move.to_square)

            if is_last:
                color = LIGHT_SQ_LASTMOVE if is_light else DARK_SQ_LASTMOVE
            else:
                color = LIGHT_SQ if is_light else DARK_SQ
            pygame.draw.rect(self.screen, color, (x, y, SQUARE, SQUARE))

            if square == in_check_sq:
                glow = pygame.Surface((SQUARE, SQUARE), pygame.SRCALPHA)
                pygame.draw.rect(glow, (*CHECK_RED, 130), (0, 0, SQUARE, SQUARE))
                self.screen.blit(glow, (x, y))

        # coordinate labels
        for i in range(8):
            file_letter = chr(ord('a') + (7 - i if self.flipped else i))
            fx = BOARD_X + i * SQUARE + SQUARE - 14
            fy = BOARD_Y + BOARD_SIZE - 16
            self.screen.blit(self.f_coord.render(file_letter, True, TEXT_FAINT), (fx, fy))
            rank_num = str(i + 1 if self.flipped else 8 - i)
            self.screen.blit(self.f_coord.render(rank_num, True, TEXT_FAINT),
                              (BOARD_X + 4, BOARD_Y + i * SQUARE + 2))

        if self.selected_square is not None:
            x, y = self._square_to_screen(self.selected_square)
            pygame.draw.rect(self.screen, GOLD, (x, y, SQUARE, SQUARE), width=3)

        for target in self.legal_targets:
            x, y = self._square_to_screen(target)
            is_capture = self.board.piece_at(target) is not None
            dot_surf = pygame.Surface((SQUARE, SQUARE), pygame.SRCALPHA)
            if is_capture:
                pygame.draw.circle(dot_surf, (*GOLD, 200), (SQUARE // 2, SQUARE // 2),
                                    SQUARE // 2 - 4, width=5)
            else:
                pygame.draw.circle(dot_surf, (*GOLD, 200), (SQUARE // 2, SQUARE // 2), 11)
            self.screen.blit(dot_surf, (x, y))

        for square in chess.SQUARES:
            piece = self.board.piece_at(square)
            if piece is None:
                continue
            x, y = self._square_to_screen(square)
            glyph = PIECE_GLYPH[(piece.piece_type, piece.color)]
            fill = WHITE_FILL if piece.color == chess.WHITE else BLACK_FILL
            outline = WHITE_OUTLINE if piece.color == chess.WHITE else BLACK_OUTLINE
            self._blit_outlined_glyph(glyph, int(SQUARE * 0.74), fill, outline,
                                       (x + SQUARE // 2, y + SQUARE // 2), center=True)

        pygame.draw.rect(self.screen, PANEL_BORDER, (BOARD_X, BOARD_Y, BOARD_SIZE, BOARD_SIZE),
                          width=2)

    def _get_glyph_font(self, size):
        font = self._glyph_font_cache.get(size)
        if font is None:
            font = pygame.font.SysFont("dejavusans", size)
            self._glyph_font_cache[size] = font
        return font

    def _blit_outlined_glyph(self, glyph, size, fill, outline, pos, center=False):
        font = self._get_glyph_font(size)
        outline_surf = font.render(glyph, True, outline)
        fill_surf = font.render(glyph, True, fill)
        if center:
            rect = fill_surf.get_rect(center=pos)
        else:
            rect = fill_surf.get_rect(topleft=pos)
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)]:
            self.screen.blit(outline_surf, (rect.x + dx, rect.y + dy))
        self.screen.blit(fill_surf, rect)

    def _draw_side_panel(self):
        rect = pygame.Rect(PANEL_X, BOARD_Y, PANEL_W, BOARD_SIZE)
        pygame.draw.rect(self.screen, PANEL_BG, rect, border_radius=10)
        pygame.draw.rect(self.screen, PANEL_BORDER, rect, width=1, border_radius=10)

        # eval bar
        bar_x, bar_y, bar_w, bar_h = rect.x + 16, rect.y + 16, 20, 200
        pygame.draw.rect(self.screen, BLACK_FILL, (bar_x, bar_y, bar_w, bar_h), border_radius=4)
        cp = max(-800, min(800, self.last_eval_cp))
        white_frac = 0.5 + (cp / 1600)
        white_h = int(bar_h * white_frac)
        pygame.draw.rect(self.screen, WHITE_FILL,
                          (bar_x, bar_y + (bar_h - white_h), bar_w, white_h), border_radius=4)
        eval_label = f"{cp/100:+.1f}" if abs(cp) < 5000 else ("mate" if cp > 0 else "-mate")
        eval_surf = self.f_small.render(eval_label, True, TEXT_MUTED)
        self.screen.blit(eval_surf, (bar_x - 6, bar_y + bar_h + 8))

        # move list
        list_x = rect.x + 60
        list_y = rect.y + 16
        header = self.f_body.render("Moves", True, TEXT)
        self.screen.blit(header, (list_x, list_y))
        list_y += 32

        max_rows = 15
        rows = self.move_san_history[-(max_rows):]
        start_num = len(self.move_san_history) - len(rows) + 1
        for i, (w, b) in enumerate(rows):
            n = start_num + i
            line = f"{n:>3}. {w or '':<8} {b or ''}"
            surf = self.f_mono.render(line, True, TEXT_MUTED)
            self.screen.blit(surf, (list_x, list_y))
            list_y += 22

        # buttons
        btn_y = rect.bottom - 56
        self.resign_button_rect = pygame.Rect(rect.x + 16, btn_y, PANEL_W - 32, 36)
        hovered = self.resign_button_rect.collidepoint(pygame.mouse.get_pos())
        pygame.draw.rect(self.screen, (46, 30, 28) if hovered else (36, 27, 26),
                          self.resign_button_rect, border_radius=6)
        pygame.draw.rect(self.screen, CHECK_RED, self.resign_button_rect, width=1, border_radius=6)
        resign_text = self.f_small.render("Resign", True, (220, 180, 175))
        self.screen.blit(resign_text, resign_text.get_rect(center=self.resign_button_rect.center))

    def _draw_promotion_popup(self):
        overlay = pygame.Surface((WINDOW_W, WINDOW_H), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 150))
        self.screen.blit(overlay, (0, 0))

        popup_w, popup_h = 320, 110
        popup = pygame.Rect((WINDOW_W - popup_w) // 2, (WINDOW_H - popup_h) // 2, popup_w, popup_h)
        pygame.draw.rect(self.screen, PANEL_BG, popup, border_radius=10)
        pygame.draw.rect(self.screen, GOLD, popup, width=2, border_radius=10)
        label = self.f_small.render("Promote to:", True, TEXT_MUTED)
        self.screen.blit(label, (popup.x + 16, popup.y + 10))

        self.promo_rects = []
        color = self.human_color
        fill = WHITE_FILL if color == chess.WHITE else BLACK_FILL
        outline = WHITE_OUTLINE if color == chess.WHITE else BLACK_OUTLINE
        for i, ptype in enumerate(PROMOTION_CHOICES):
            cx = popup.x + 50 + i * 70
            cy = popup.y + 68
            r = pygame.Rect(cx - 30, cy - 30, 60, 60)
            hovered = r.collidepoint(pygame.mouse.get_pos())
            pygame.draw.rect(self.screen, (44, 42, 37) if hovered else (34, 32, 28), r,
                              border_radius=8)
            glyph = PIECE_GLYPH[(ptype, color)]
            self._blit_outlined_glyph(glyph, 40, fill, outline, r.center, center=True)
            self.promo_rects.append(r)

    def _draw_gameover_overlay(self):
        overlay = pygame.Surface((WINDOW_W, WINDOW_H), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 170))
        self.screen.blit(overlay, (0, 0))

        popup_w, popup_h = 440, 200
        popup = pygame.Rect((WINDOW_W - popup_w) // 2, (WINDOW_H - popup_h) // 2, popup_w, popup_h)
        pygame.draw.rect(self.screen, PANEL_BG, popup, border_radius=12)
        pygame.draw.rect(self.screen, GOLD, popup, width=2, border_radius=12)

        text_surf = self.f_result.render(self.game_over_text, True, TEXT)
        text_rect = text_surf.get_rect(center=(popup.centerx, popup.y + 60))
        if text_rect.width > popup_w - 40:
            text_surf = self.f_body.render(self.game_over_text, True, TEXT)
            text_rect = text_surf.get_rect(center=(popup.centerx, popup.y + 60))
        self.screen.blit(text_surf, text_rect)

        btn_w, btn_h, gap = 170, 44, 20
        total_w = btn_w * 2 + gap
        by = popup.y + 120
        self.playagain_button_rect = pygame.Rect(popup.centerx - total_w // 2, by, btn_w, btn_h)
        self.menu_button_rect = pygame.Rect(popup.centerx + gap // 2, by, btn_w, btn_h)
        for rect, label in [(self.playagain_button_rect, "Play Again"),
                             (self.menu_button_rect, "Menu")]:
            hovered = rect.collidepoint(pygame.mouse.get_pos())
            pygame.draw.rect(self.screen, (37, 35, 31) if hovered else (30, 28, 25),
                              rect, border_radius=8)
            pygame.draw.rect(self.screen, GOLD, rect, width=1, border_radius=8)
            label_surf = self.f_small.render(label, True, TEXT)
            self.screen.blit(label_surf, label_surf.get_rect(center=rect.center))


def main():
    app = App()
    app.run()


if __name__ == "__main__":
    main()
