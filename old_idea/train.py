"""
AlphaZero Self-play 학습
M4 Mac MPS 자동 감지 및 활용
"""

import sys
import os
# 같은 폴더에 있으므로 path 설정 불필요

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
import time
from tqdm import tqdm

from old_idea.env import MushroomGame
from old_idea.model import MushroomNet, move_to_index, ACTION_SIZE, save_model
from old_idea.mcts import MCTS

# ================================
# 하이퍼파라미터
# ================================
NUM_ITERATIONS      = 100   # 전체 학습 이터레이션
GAMES_PER_ITER      = 20    # 이터레이션당 self-play 게임 수
MCTS_SIMULATIONS    = 100   # MCTS 시뮬레이션 수
REPLAY_BUFFER_SIZE  = 50000
BATCH_SIZE          = 256
EPOCHS_PER_ITER     = 5
LR                  = 1e-3
TEMPERATURE_THRESHOLD = 10  # 이 턴 이후 temperature=0
CHECKPOINT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checkpoints')

os.makedirs(CHECKPOINT_DIR, exist_ok=True)


def get_device():
    """M4 Mac MPS 우선, 없으면 CUDA, 없으면 CPU"""
    if torch.backends.mps.is_available():
        print("✅ MPS (Apple Silicon) 사용")
        return torch.device('mps')
    elif torch.cuda.is_available():
        print("✅ CUDA GPU 사용")
        return torch.device('cuda')
    else:
        print("⚠️  CPU 사용 (느릴 수 있음)")
        return torch.device('cpu')


def self_play_game(model, device, num_simulations=MCTS_SIMULATIONS):
    """한 게임 self-play → 학습 데이터 생성"""
    game = MushroomGame()
    mcts = MCTS(model, device=str(device), num_simulations=num_simulations, add_noise=True)

    examples = []
    turn = 0

    while not game.is_terminal():
        temperature = 1.0 if turn < TEMPERATURE_THRESHOLD else 0.0
        state = game.get_state_tensor()
        moves, probs = mcts.get_action_probs(game, temperature=temperature)

        policy_target = np.zeros(ACTION_SIZE, dtype=np.float32)
        for move, prob in zip(moves, probs):
            if move is not None:
                policy_target[move_to_index(*move)] = prob

        examples.append({
            'state': state,
            'policy': policy_target,
            'player': game.current_player,
        })

        move_idx = np.random.choice(len(moves), p=probs)
        chosen_move = moves[move_idx]

        if chosen_move is None:
            game.pass_turn()
        else:
            game.apply_move(*chosen_move)

        turn += 1
        if turn > 300:
            break

    winner = game.get_winner()
    training_data = []
    for ex in examples:
        if winner == 0:        value = 0.0
        elif winner == ex['player']: value = 1.0
        else:                  value = -1.0
        training_data.append((ex['state'], ex['policy'], value))

    return training_data, game.scores


def train_epoch(model, optimizer, replay_buffer, device):
    model.train()
    if len(replay_buffer) < BATCH_SIZE:
        return None

    batch = random.sample(replay_buffer, BATCH_SIZE)
    states, policies, values = zip(*batch)

    states   = torch.FloatTensor(np.array(states)).to(device)
    policies = torch.FloatTensor(np.array(policies)).to(device)
    values   = torch.FloatTensor(np.array(values)).unsqueeze(1).to(device)

    log_p, v = model(states)
    policy_loss = -(policies * log_p).sum(dim=1).mean()
    value_loss  = nn.MSELoss()(v, values)
    loss = policy_loss + value_loss

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    return {
        'loss': loss.item(),
        'policy_loss': policy_loss.item(),
        'value_loss': value_loss.item()
    }


def train():
    device = get_device()

    model = MushroomNet(channels=16, num_res_blocks=2)
    model.to(device)
    print(f"모델 크기: {model.get_model_size_mb():.2f}MB")
    print(f"파라미터: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, NUM_ITERATIONS)
    replay_buffer = deque(maxlen=REPLAY_BUFFER_SIZE)

    total_steps = NUM_ITERATIONS * GAMES_PER_ITER
    overall_bar = tqdm(
        total=total_steps, desc="전체 진행률", unit="game",
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"
    )

    for iteration in range(1, NUM_ITERATIONS + 1):
        iter_losses = []
        iter_scores = []

        # Self-play
        selfplay_bar = tqdm(
            total=GAMES_PER_ITER,
            desc=f"  Iter {iteration:03d}/{NUM_ITERATIONS} self-play",
            leave=False, unit="game"
        )
        for _ in range(GAMES_PER_ITER):
            data, scores = self_play_game(model, device)
            replay_buffer.extend(data)
            iter_scores.append(scores)
            selfplay_bar.update(1)
            selfplay_bar.set_postfix({
                'buf': len(replay_buffer),
                'P1': scores[0], 'P2': scores[1]
            })
            overall_bar.update(1)
        selfplay_bar.close()

        # 학습
        epoch_bar = tqdm(
            total=EPOCHS_PER_ITER,
            desc=f"  Iter {iteration:03d}/{NUM_ITERATIONS} 학습    ",
            leave=False, unit="epoch"
        )
        for _ in range(EPOCHS_PER_ITER):
            result = train_epoch(model, optimizer, replay_buffer, device)
            if result:
                iter_losses.append(result)
                epoch_bar.set_postfix({
                    'loss': f"{result['loss']:.4f}",
                    'P': f"{result['policy_loss']:.4f}",
                    'V': f"{result['value_loss']:.4f}"
                })
            epoch_bar.update(1)
        epoch_bar.close()

        # 이터레이션 요약
        avg_score = np.mean(iter_scores, axis=0)
        avg_loss  = np.mean([l['loss'] for l in iter_losses]) if iter_losses else 0
        overall_bar.set_postfix({
            'iter': f"{iteration}/{NUM_ITERATIONS}",
            'loss': f"{avg_loss:.4f}",
            'P1': f"{avg_score[0]:.1f}",
            'P2': f"{avg_score[1]:.1f}"
        })

        scheduler.step()

        # 체크포인트
        if iteration % 10 == 0:
            path = os.path.join(CHECKPOINT_DIR, f'model_iter{iteration:03d}.pt')
            save_model(model, path)

    overall_bar.close()

    # 최종 저장
    final_pt   = os.path.join(CHECKPOINT_DIR, 'model_final.pt')
    final_bin  = os.path.join(CHECKPOINT_DIR, 'model_weights.bin')
    save_model(model, final_pt)
    model.export_weights(final_bin)

    print(f"\n✅ 학습 완료!")
    print(f"   PyTorch 모델: {final_pt}")
    print(f"   C++ 바이너리: {final_bin}")
    print(f"\n→ {final_bin} 을 submit/ 폴더에 model_weights.bin 으로 복사 후 제출하세요")
    return model


if __name__ == '__main__':
    train()