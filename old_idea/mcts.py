"""
MCTS - AlphaZero 버전
MPS/CUDA/CPU 자동 대응
"""

import sys
import os
# 같은 폴더에 있으므로 path 설정 불필요

import numpy as np
import math
import torch

C_PUCT = 1.5
PASS_ACTION = None


class MCTSNode:
    __slots__ = ['parent','move','prior','visit_count','value_sum','children','is_expanded']

    def __init__(self, parent=None, move=None, prior=0.0):
        self.parent = parent
        self.move = move
        self.prior = prior
        self.visit_count = 0
        self.value_sum = 0.0
        self.children = {}
        self.is_expanded = False

    @property
    def value(self):
        return self.value_sum / self.visit_count if self.visit_count > 0 else 0.0

    def ucb(self, parent_visits):
        return self.value + C_PUCT * self.prior * math.sqrt(parent_visits) / (1 + self.visit_count)


class MCTS:
    def __init__(self, model, device='cpu', num_simulations=100, add_noise=True):
        self.model = model
        self.device = device
        self.num_simulations = num_simulations
        self.add_noise = add_noise

    def _predict(self, game):
        """신경망 추론 - MPS/CPU 자동 처리"""
        from old_idea.model import move_to_index, ACTION_SIZE

        valid_moves = game.get_valid_moves_fast()
        state = game.get_state_tensor()

        self.model.eval()
        with torch.no_grad():
            x = torch.FloatTensor(state).unsqueeze(0)
            # MPS는 float32만 지원
            x = x.to(self.device)
            log_p, v = self.model(x)
            p = torch.exp(log_p).squeeze(0).cpu().numpy()

        # 유효 수 마스킹
        mask = np.zeros(ACTION_SIZE, dtype=np.float32)
        for m in valid_moves:
            mask[move_to_index(*m)] = 1.0

        p *= mask
        s = p.sum()
        p = p / s if s > 1e-8 else mask / (mask.sum() + 1e-8)

        # Dirichlet 노이즈 (학습 시 다양성)
        if self.add_noise and valid_moves:
            noise = np.random.dirichlet([0.3] * len(valid_moves))
            for i, m in enumerate(valid_moves):
                idx = move_to_index(*m)
                p[idx] = 0.75 * p[idx] + 0.25 * noise[i]

        return p, v.item(), valid_moves

    def _expand(self, node, valid_moves, policy):
        from old_idea.model import move_to_index
        for move in valid_moves:
            idx = move_to_index(*move)
            node.children[move] = MCTSNode(parent=node, move=move, prior=float(policy[idx]))
        node.children[None] = MCTSNode(parent=node, move=None, prior=0.05)
        node.is_expanded = True

    def _backpropagate(self, path, value):
        for node in reversed(path):
            node.visit_count += 1
            node.value_sum += value
            value = -value

    def search(self, game):
        root = MCTSNode()
        policy, _, valid_moves = self._predict(game)
        self._expand(root, valid_moves, policy)

        for _ in range(self.num_simulations):
            node = root
            game_clone = game.clone()
            path = [node]

            # Selection
            while node.is_expanded and not game_clone.is_terminal():
                node = max(node.children.values(), key=lambda n: n.ucb(node.visit_count))
                path.append(node)
                if node.move is None:
                    game_clone.pass_turn()
                else:
                    game_clone.apply_move(*node.move)

            # Expansion & Evaluation
            if game_clone.is_terminal():
                winner = game_clone.get_winner()
                cp = game_clone.current_player
                value = 0.0 if winner == 0 else (1.0 if winner == cp else -1.0)
            else:
                vm = game_clone.get_valid_moves_fast()
                pol, value, _ = self._predict(game_clone)
                self._expand(node, vm, pol)

            self._backpropagate(path, value)

        return root

    def get_action_probs(self, game, temperature=1.0):
        root = self.search(game)
        moves = list(root.children.keys())
        visits = np.array([root.children[m].visit_count for m in moves], dtype=np.float32)

        if temperature == 0:
            best = np.argmax(visits)
            probs = np.zeros(len(moves))
            probs[best] = 1.0
        else:
            visits = visits ** (1.0 / temperature)
            probs = visits / visits.sum()

        return moves, probs

    def best_move(self, game):
        moves, probs = self.get_action_probs(game, temperature=0)
        return moves[np.argmax(probs)]