"""
AlphaZero 신경망 - C++ 추론용 경량 버전
채널: 16, ResBlock: 2 → forward ~1ms
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import struct

ROWS = 10
COLS = 17
ACTION_SIZE = 8415

# 인덱스 매핑
_move_to_idx = {}
_idx_to_move = []
_i = 0
for _r1 in range(ROWS):
    for _r2 in range(_r1, ROWS):
        for _c1 in range(COLS):
            for _c2 in range(_c1, COLS):
                _move_to_idx[(_r1, _c1, _r2, _c2)] = _i
                _idx_to_move.append((_r1, _c1, _r2, _c2))
                _i += 1

def move_to_index(r1, c1, r2, c2): return _move_to_idx[(r1, c1, r2, c2)]
def index_to_move(idx): return _idx_to_move[idx]


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
        )
    def forward(self, x):
        return F.relu(self.net(x) + x)


class MushroomNet(nn.Module):
    def __init__(self, channels=16, num_res_blocks=2, policy_hidden=128):
        super().__init__()
        self.channels = channels
        self.num_res_blocks = num_res_blocks
        self.policy_hidden = policy_hidden

        self.input_conv = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU()
        )
        self.res_blocks = nn.Sequential(
            *[ResBlock(channels) for _ in range(num_res_blocks)]
        )
        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, 8, 1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(8 * ROWS * COLS, policy_hidden),
            nn.ReLU(),
            nn.Linear(policy_hidden, ACTION_SIZE)
        )
        self.value_head = nn.Sequential(
            nn.Conv2d(channels, 4, 1, bias=False),
            nn.BatchNorm2d(4),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(4 * ROWS * COLS, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh()
        )

    def forward(self, x):
        x = self.input_conv(x)
        x = self.res_blocks(x)
        p = F.log_softmax(self.policy_head(x), dim=1)
        v = self.value_head(x)
        return p, v

    def predict(self, state: np.ndarray, valid_moves: list, device='cpu'):
        self.eval()
        with torch.no_grad():
            x = torch.FloatTensor(state).unsqueeze(0).to(device)
            log_p, v = self.forward(x)
            p = torch.exp(log_p).squeeze(0).cpu().numpy()

        mask = np.zeros(ACTION_SIZE, dtype=np.float32)
        for m in valid_moves:
            mask[move_to_index(*m)] = 1.0
        p *= mask
        s = p.sum()
        p = p / s if s > 1e-8 else mask / (mask.sum() + 1e-8)
        return p, v.item()

    def get_model_size_mb(self):
        return sum(p.numel() * p.element_size() for p in self.parameters()) / (1024**2)

    def export_weights(self, path: str):
        """C++에서 읽을 수 있는 바이너리로 가중치 내보내기"""
        self.eval()
        # BatchNorm을 추론 모드로 고정
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

        weights = []

        def add_conv(conv, bn):
            # conv weight: [out_ch, in_ch, kH, kW]
            weights.append(conv.weight.data.cpu().numpy().astype(np.float32))
            # bn: gamma, beta, mean, var
            weights.append(bn.weight.data.cpu().numpy().astype(np.float32))
            weights.append(bn.bias.data.cpu().numpy().astype(np.float32))
            weights.append(bn.running_mean.cpu().numpy().astype(np.float32))
            weights.append(bn.running_var.cpu().numpy().astype(np.float32))

        def add_linear(fc):
            weights.append(fc.weight.data.cpu().numpy().astype(np.float32))
            weights.append(fc.bias.data.cpu().numpy().astype(np.float32))

        # input conv + bn
        add_conv(self.input_conv[0], self.input_conv[1])

        # res blocks
        for block in self.res_blocks:
            add_conv(block.net[0], block.net[1])
            add_conv(block.net[3], block.net[4])

        # policy head: conv1x1 + bn
        add_conv(self.policy_head[0], self.policy_head[1])
        add_linear(self.policy_head[4])  # Linear(8*10*17, 128)
        add_linear(self.policy_head[6])  # Linear(128, ACTION_SIZE)

        # value head: conv1x1 + bn
        add_conv(self.value_head[0], self.value_head[1])
        add_linear(self.value_head[4])   # Linear(4*10*17, 64)
        add_linear(self.value_head[6])   # Linear(64, 1)

        # 바이너리로 저장
        with open(path, 'wb') as f:
            # 헤더: channels, num_res_blocks, policy_hidden
            f.write(struct.pack('iii', self.channels, self.num_res_blocks, self.policy_hidden))
            for w in weights:
                flat = w.flatten()
                f.write(struct.pack('i', len(flat)))
                f.write(flat.tobytes())

        size_mb = os.path.getsize(path) / (1024**2)
        print(f"가중치 내보내기 완료: {path} ({size_mb:.2f}MB)")


def save_model(model, path):
    torch.save(model.state_dict(), path)
    print(f"저장: {path} ({os.path.getsize(path)/1024**2:.2f}MB)")

def load_model(path, device='cpu', **kwargs):
    model = MushroomNet(**kwargs)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device)


if __name__ == '__main__':
    model = MushroomNet()
    n = sum(p.numel() for p in model.parameters())
    print(f"파라미터: {n:,} ({model.get_model_size_mb():.2f}MB)")

    # 테스트 export
    model.export_weights('/tmp/test_weights.bin')

    # 크기 확인
    import os
    print(f"바이너리 크기: {os.path.getsize('/tmp/test_weights.bin')/1024**2:.2f}MB")