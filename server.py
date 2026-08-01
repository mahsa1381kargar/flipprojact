from __future__ import annotations

import argparse
from typing import Dict, List, Optional, Tuple

import flwr as fl
from flwr.common import EvaluateIns, FitIns, Metrics, Parameters
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg


def weighted_average_eval(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    if not metrics:
        return {}

    total_examples = sum(num_examples for num_examples, _ in metrics)
    if total_examples == 0:
        return {}

    accuracy = sum(
        num_examples * float(m.get("accuracy", 0.0))
        for num_examples, m in metrics
    ) / total_examples

    return {"accuracy": accuracy}


def aggregate_fit_metrics(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    if not metrics:
        return {}

    # فقط برای حذف warning و امکان توسعه بعدی
    total_examples = sum(num_examples for num_examples, _ in metrics)

    num_high = 0
    num_low = 0
    for _, m in metrics:
        spec = str(m.get("spec", "")).lower()
        if spec == "high":
            num_high += 1
        elif spec == "low":
            num_low += 1

    return {
        "num_clients": len(metrics),
        "total_examples": total_examples,
        "num_high_clients": num_high,
        "num_low_clients": num_low,
    }


class FLiPStrategy(FedAvg):
    def __init__(self, policy: str = "pred") -> None:
        super().__init__(
            fraction_fit=1.0,
            fraction_evaluate=1.0,
            min_fit_clients=2,
            min_evaluate_clients=2,
            min_available_clients=2,
            fit_metrics_aggregation_fn=aggregate_fit_metrics,
            evaluate_metrics_aggregation_fn=weighted_average_eval,
        )

        self.policy = policy
        self.current_round = 0

        # proxy_cid -> spec
        self.client_specs: Dict[str, str] = {}

        # proxy_cid -> logical cid
        self.client_names: Dict[str, str] = {}

    def _update_client_info_from_metrics(
        self,
        client: ClientProxy,
        metrics: Optional[Metrics],
    ) -> None:
        if not metrics:
            return

        proxy_cid = client.cid

        logical_cid = metrics.get("cid")
        spec = metrics.get("spec")

        if isinstance(logical_cid, str) and logical_cid.strip():
            self.client_names[proxy_cid] = logical_cid.strip()

        if isinstance(spec, str) and spec.strip():
            self.client_specs[proxy_cid] = spec.strip().lower()

    def _debug_connected_clients(self, clients: List[ClientProxy]) -> None:
        print("\n[FLiP Debug] Connected clients this round:")
        for client in clients:
            proxy_cid = client.cid
            logical_cid = self.client_names.get(proxy_cid, "?")
            spec = self.client_specs.get(proxy_cid, "unknown")
            print(
                f"  proxy_cid={proxy_cid} | logical_cid={logical_cid} | spec={spec}"
            )

    def _debug_known_specs(self) -> None:
        print("[FLiP Debug] Known client specs:")
        if not self.client_specs:
            print("  (none)")
            return

        for proxy_cid, spec in self.client_specs.items():
            logical_cid = self.client_names.get(proxy_cid, "?")
            print(
                f"  proxy_cid={proxy_cid} | logical_cid={logical_cid} | spec={spec}"
            )

    def _filter_clients(self, clients: List[ClientProxy]) -> List[ClientProxy]:
        if self.policy != "pred":
            print("[FLiP Debug] Filter OFF -> policy is baseline")
            return clients

        known_low_exists = any(spec == "low" for spec in self.client_specs.values())
        if not known_low_exists:
            print("[FLiP Debug] Filter OFF -> no known low client yet")
            return clients

        filtered = [
            client
            for client in clients
            if self.client_specs.get(client.cid, "unknown") != "low"
        ]

        print(
            f"[FLiP Debug] Filter ON -> kept {len(filtered)} of {len(clients)} clients"
        )

        if not filtered:
            print("[FLiP Debug] Warning -> all clients filtered out, fallback to all")
            return clients

        return filtered

    def configure_fit(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager,
    ):
        self.current_round = server_round

        sample_size, min_num_clients = self.num_fit_clients(
            client_manager.num_available()
        )
        clients = client_manager.sample(
            num_clients=sample_size,
            min_num_clients=min_num_clients,
        )

        self._debug_connected_clients(clients)
        self._debug_known_specs()

        selected_clients = self._filter_clients(clients)
        tr = 1 if len(selected_clients) < len(clients) else 0

        print(
            f"[FLiP Server] Round {server_round}: "
            f"T^r={tr} | selected_clients={len(selected_clients)}"
        )

        fit_config = {
            "server_round": server_round,
            "policy": self.policy,
            "T_r": tr,
        }

        fit_ins = FitIns(parameters, fit_config)
        return [(client, fit_ins) for client in selected_clients]

    def configure_evaluate(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager,
    ):
        if self.fraction_evaluate == 0.0:
            return []

        sample_size, min_num_clients = self.num_evaluation_clients(
            client_manager.num_available()
        )
        clients = client_manager.sample(
            num_clients=sample_size,
            min_num_clients=min_num_clients,
        )

        selected_clients = self._filter_clients(clients)

        evaluate_config = {
            "server_round": server_round,
            "policy": self.policy,
        }

        evaluate_ins = EvaluateIns(parameters, evaluate_config)
        return [(client, evaluate_ins) for client in selected_clients]

    def aggregate_fit(self, server_round, results, failures):
        for client, fit_res in results:
            self._update_client_info_from_metrics(client, fit_res.metrics)

            proxy_cid = client.cid
            logical_cid = self.client_names.get(proxy_cid, proxy_cid)
            spec = self.client_specs.get(proxy_cid, "unknown")

            print(
                f"[FLiP Server] Fit metrics: proxy_cid={proxy_cid} "
                f"logical_cid={logical_cid} spec={spec}"
            )

        return super().aggregate_fit(server_round, results, failures)

    def aggregate_evaluate(self, server_round, results, failures):
        for client, evaluate_res in results:
            self._update_client_info_from_metrics(client, evaluate_res.metrics)

            proxy_cid = client.cid
            logical_cid = self.client_names.get(proxy_cid, proxy_cid)
            spec = self.client_specs.get(proxy_cid, "unknown")

            print(
                f"[FLiP Server] Evaluate metrics: proxy_cid={proxy_cid} "
                f"logical_cid={logical_cid} spec={spec}"
            )

        return super().aggregate_evaluate(server_round, results, failures)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--policy",
        type=str,
        default="pred",
        choices=["baseline", "pred"],
        help="Client selection policy",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=12,
        help="Number of federated learning rounds",
    )
    parser.add_argument(
        "--address",
        type=str,
        default="127.0.0.1:8080",
        help="Server address",
    )
    args = parser.parse_args()

    strategy = FLiPStrategy(policy=args.policy)

    print("=" * 70)
    print(f"[FLiP Server] Starting server on {args.address}")
    print(f"[FLiP Server] POLICY = {args.policy}")
    print(f"[FLiP Server] ROUNDS = {args.rounds}")
    print("=" * 70)

    fl.server.start_server(
        server_address=args.address,
        config=fl.server.ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
    )


if __name__ == "__main__":
    main()
