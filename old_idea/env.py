"""
버섯 밭 게임 환경
- 10행 × 17열 격자
- 합이 10인 직사각형 선택
- 2인 턴제 게임
"""

import numpy as np
from typing import List, Tuple, Optional

ROWS = 10
COLS = 17
TARGET_SUM = 10

class MushroomGame:
    def __init__(self, board: Optional[np.ndarray] = None):
        if board is not None:
            self.board = board.copy().astype(np.int8)  # 0 = 제거됨
        else:
            self.board = np.random.randint(1, 10, (ROWS, COLS), dtype=np.int8)

        # 점령 현황: 0 = 없음, 1 = player1, 2 = player2
        self.ownership = np.zeros((ROWS, COLS), dtype=np.int8)
        self.current_player = 1  # 1 or 2
        self.consecutive_passes = 0
        self.scores = [0, 0]  # [player1, player2]

        # prefix sum 초기화
        self._build_prefix_sum()

    def _build_prefix_sum(self):
        """2D prefix sum으로 O(1) 직사각형 합 계산"""
        self.prefix = np.zeros((ROWS + 1, COLS + 1), dtype=np.int32)
        for r in range(ROWS):
            for c in range(COLS):
                val = self.board[r][c]  # 0이면 제거된 칸
                self.prefix[r+1][c+1] = (val + self.prefix[r][c+1]
                                         + self.prefix[r+1][c]
                                         - self.prefix[r][c])

    def rect_sum(self, r1, c1, r2, c2) -> int:
        """(r1,c1)~(r2,c2) 직사각형의 버섯 숫자 합"""
        return (self.prefix[r2+1][c2+1]
                - self.prefix[r1][c2+1]
                - self.prefix[r2+1][c1]
                + self.prefix[r1][c1])

    def is_valid_move(self, r1, c1, r2, c2) -> bool:
        """유효한 수인지 확인"""
        if r1 < 0 or c1 < 0 or r2 >= ROWS or c2 >= COLS:
            return False
        if r1 > r2 or c1 > c2:
            return False
        # 합이 TARGET_SUM인지
        if self.rect_sum(r1, c1, r2, c2) != TARGET_SUM:
            return False
        # 직사각형 안에 버섯이 최소 1개 있어야 함 (Rule 2)
        # 네 변에 인접한 버섯이 있어야 함 = 각 행/열에 버섯이 있어야 함
        # 실제로는 "버섯이 있는 칸의 합"이 10이므로 자동 보장됨
        # 단, 버섯이 없는 칸(0)은 합에 포함 안 되므로 rect_sum이 10이면 OK
        return True

    def get_valid_moves(self) -> List[Tuple[int,int,int,int]]:
        """현재 상태에서 유효한 모든 수 반환"""
        moves = []
        for r1 in range(ROWS):
            for r2 in range(r1, ROWS):
                # sliding window on columns
                col_sum = 0
                # 초기화
                prefix_col = np.zeros(COLS + 1, dtype=np.int32)
                for c in range(COLS):
                    # r1~r2, 0~c 합
                    prefix_col[c+1] = prefix_col[c] + self.rect_sum(r1, c, r2, c)

                for c1 in range(COLS):
                    for c2 in range(c1, COLS):
                        s = prefix_col[c2+1] - prefix_col[c1]
                        if s == TARGET_SUM:
                            moves.append((r1, c1, r2, c2))
                        elif s > TARGET_SUM:
                            break  # c2 더 늘려봤자 커지기만 함 (숫자 1~9)
        return moves

    def get_valid_moves_fast(self) -> List[Tuple[int,int,int,int]]:
        """prefix sum 활용한 빠른 유효 수 탐색"""
        moves = []
        for r1 in range(ROWS):
            for r2 in range(r1, ROWS):
                c1 = 0
                for c2 in range(COLS):
                    s = self.rect_sum(r1, c1, r2, c2)
                    while s > TARGET_SUM and c1 <= c2:
                        c1 += 1
                        s = self.rect_sum(r1, c1, r2, c2) if c1 <= c2 else 0
                    if c1 <= c2 and s == TARGET_SUM:
                        moves.append((r1, c1, r2, c2))
        return moves

    def apply_move(self, r1, c1, r2, c2):
        """수를 적용하고 보드 상태 업데이트"""
        player = self.current_player
        cells = (r2 - r1 + 1) * (c2 - c1 + 1)

        # 상대방 점령지 뺏기
        for r in range(r1, r2+1):
            for c in range(c1, c2+1):
                prev_owner = self.ownership[r][c]
                if prev_owner != 0 and prev_owner != player:
                    self.scores[prev_owner - 1] -= 1
                self.ownership[r][c] = player
                self.board[r][c] = 0  # 버섯 제거

        self.scores[player - 1] += cells
        self.consecutive_passes = 0
        self._build_prefix_sum()

        # 턴 교체
        self.current_player = 3 - self.current_player

    def pass_turn(self):
        self.consecutive_passes += 1
        self.current_player = 3 - self.current_player

    def is_terminal(self) -> bool:
        return self.consecutive_passes >= 2

    def get_winner(self) -> int:
        """0: 무승부, 1: player1 승, 2: player2 승"""
        if self.scores[0] > self.scores[1]:
            return 1
        elif self.scores[1] > self.scores[0]:
            return 2
        return 0

    def get_state_tensor(self) -> np.ndarray:
        """신경망 입력용 상태 텐서 (3 × ROWS × COLS)"""
        state = np.zeros((3, ROWS, COLS), dtype=np.float32)
        state[0] = self.board / 9.0  # 버섯 숫자 정규화
        state[1] = (self.ownership == self.current_player).astype(np.float32)
        state[2] = (self.ownership == (3 - self.current_player)).astype(np.float32)
        return state

    def clone(self):
        g = MushroomGame.__new__(MushroomGame)
        g.board = self.board.copy()
        g.ownership = self.ownership.copy()
        g.current_player = self.current_player
        g.consecutive_passes = self.consecutive_passes
        g.scores = self.scores.copy()
        g.prefix = self.prefix.copy()
        return g

    def __repr__(self):
        lines = []
        for r in range(ROWS):
            row = []
            for c in range(COLS):
                if self.board[r][c] == 0:
                    if self.ownership[r][c] == 1:
                        row.append('A')
                    elif self.ownership[r][c] == 2:
                        row.append('B')
                    else:
                        row.append('.')
                else:
                    row.append(str(self.board[r][c]))
            lines.append(' '.join(row))
        lines.append(f"Score: P1={self.scores[0]}, P2={self.scores[1]}, Turn=P{self.current_player}")
        return '\n'.join(lines)


def move_to_index(r1, c1, r2, c2) -> int:
    """(r1,c1,r2,c2) → 단일 인덱스"""
    # r1: 0~9, r2: r1~9, c1: 0~16, c2: c1~16
    # 인덱스화: (r1 * ROWS_half + r2_offset) * COLS_pairs + (c1 * COLS_half + c2_offset)
    ri = r1 * ROWS + r2  # 간단하게 r1*10+r2 (0~99)
    ci = c1 * COLS + c2  # c1*17+c2 (0~288)
    return ri * (COLS * COLS) + ci  # 최대 100 * 289 = 28900


def index_to_move(idx) -> Tuple[int,int,int,int]:
    ci = idx % (COLS * COLS)
    ri = idx // (COLS * COLS)
    r1, r2 = ri // ROWS, ri % ROWS
    c1, c2 = ci // COLS, ci % COLS
    return r1, c1, r2, c2


ACTION_SIZE = ROWS * ROWS * COLS * COLS  # 28900 (실제 유효한 것만 사용)


if __name__ == '__main__':
    # 테스트
    board_str = [
        "52466443835422223",
        "13254826938785712",
        "87598398564241564",
        "72722154162442227",
        "43968227685821641",
        "27727492381231148",
        "56138649164249527",
        "36281415328768234",
        "62682694189422313",
        "62269566965435457",
    ]
    board = np.array([[int(c) for c in row] for row in board_str], dtype=np.int8)
    game = MushroomGame(board)
    print(game)
    moves = game.get_valid_moves_fast()
    print(f"\n유효한 수: {len(moves)}개")
    print("처음 5개:", moves[:5])