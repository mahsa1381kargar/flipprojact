from __future__ import annotations

import argparse
import time
from collections import OrderedDict
from typing import Dict, List, Tuple

import flwr as fl
import numpy as np
import torch
import torch.nn as nn


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(10, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 2)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


def get_parameters(model: nn.Module) -> List[np.ndarray]:
    return [val.cpu().numpy() for _, val in model.state_dict().items()]


def set_parameters(model: nn.Module, parameters: List[np.ndarray]) -> None:
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = OrderedDict(
        {k: torch.tensor(v) for k, v in params_dict}
    )
    model.load_state_dict(state_dict, strict=True)


class FLiPClient(fl.client.NumPyClient):
    def __init__(self, cid: str, spec: str, sleep_delay: float) -> None:
        self.cid = cid
        self.spec = spec.lower()
        self.sleep_delay = sleep_delay

        self.model = Net()

        rng = np.random.default_rng(seed=42 if cid == "client1" else 99)
        self.x_train = rng.normal(size=(100, 10)).astype(np.float32)
        self.y_train = rng.integers(0, 2, size=(100,)).astype(np.int64)

        self.x_test = rng.normal(size=(40, 10)).astype(np.float32)
        self.y_test = rng.integers(0, 2, size=(40,)).astype(np.int64)

    def get_parameters(self, config):
        return get_parameters(self.model)

    def fit(self, parameters, config):
        set_parameters(self.model, parameters)

        print(
            f"[Client {self.cid}] fit() called | "
            f"spec={self.spec} | round={config.get('server_round')}"
        )

        if self.sleep_delay > 0:
            time.sleep(self.sleep_delay)

        # شبیه‌سازی یک آپدیت خیلی ساده
        current_params = get_parameters(self.model)
        updated_params = [p + np.random.normal(0, 0.001, p.shape) for p in current_params]

        set_parameters(self.model, updated_params)

        metrics = {
            "cid": self.cid,
            "spec": self.spec,
        }

        return get_parameters(self.model), len(self.x_train), metrics

    def evaluate(self, parameters, config):
        set_parameters(self.model, parameters)

        print(
            f"[Client {self.cid}] evaluate() called | "
            f"spec={self.spec} | round={config.get('server_round')}"
        )

        if self.sleep_delay > 0:
            time.sleep(self.sleep_delay)

        logits = self.model(torch.tensor(self.x_test))
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        accuracy = float((preds == self.y_test).mean())
        loss = float(1.0 - accuracy)

        metrics = {
            "accuracy": accuracy,
            "cid": self.cid,
            "spec": self.spec,
        }

        return loss, len(self.x_test), metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cid", type=str, required=True, help="Logical client id")
    parser.add_argument(
        "--spec",
        type=str,
        required=True,
        choices=["high", "low"],
        help="Client hardware spec",
    )
    parser.add_argument(
        "--sleep_delay",
        type=float,
        default=0.0,
        help="Artificial delay to simulate slower clients",
    )
    parser.add_argument(
        "--server_address",
        type=str,
        default="127.0.0.1:8080",
        help="FL server address",
    )
    args = parser.parse_args()

    client = FLiPClient(
        cid=args.cid,
        spec=args.spec,
        sleep_delay=args.sleep_delay,
    )

    print(
        f"[Client {args.cid}] Connecting to {args.server_address} "
        f"with spec={args.spec}"
    )

    fl.client.start_numpy_client(
        server_address=args.server_address,
        client=client,
    )


if __name__ == "__main__":
    main()
