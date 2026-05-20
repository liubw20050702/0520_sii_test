"""SFT training with delayed online eval.

This driver is for SFT jobs where rollout generation does not need SGLang, but
the final evaluation should still use Slime's online SGLang eval path. It keeps
the first training phase free of SGLang/offload churn, then starts SGLang only
when an eval step is reached.
"""

from __future__ import annotations

import logging
from argparse import Namespace

import ray

from slime.ray.placement_group import allocate_train_group, create_placement_groups, create_rollout_manager
from slime.utils.arguments import parse_args
from slime.utils.logging_utils import configure_logger, finish_tracking, init_tracking, update_tracking_open_metrics
from slime.utils.misc import should_run_periodic_action

logger = logging.getLogger(__name__)


def _clone_args(args: Namespace, **overrides) -> Namespace:
    values = vars(args).copy()
    values.update(overrides)
    return Namespace(**values)


def _create_actor_model(args: Namespace, pgs):
    if args.use_critic:
        raise ValueError("train_sft_late_eval only supports actor-only SFT, not critic/PPO training.")

    actor_model = allocate_train_group(
        args=args,
        num_nodes=args.actor_num_nodes,
        num_gpus_per_node=args.actor_num_gpus_per_node,
        pg=pgs["actor"],
    )
    start_rollout_ids = ray.get(
        actor_model.async_init(
            args,
            role="actor",
            with_ref=args.kl_coef != 0 or args.use_kl_loss,
            with_opd_teacher=False,
        )
    )
    if len(set(start_rollout_ids)) != 1:
        raise RuntimeError(f"Inconsistent start_rollout_ids across ranks: {start_rollout_ids}")
    if args.start_rollout_id is None:
        args.start_rollout_id = start_rollout_ids[0]
    return actor_model


def _save_if_needed(args: Namespace, rollout_manager, actor_model, rollout_id: int, num_rollout_per_epoch):
    if not should_run_periodic_action(rollout_id, args.save_interval, num_rollout_per_epoch, args.num_rollout):
        return

    actor_model.save_model(
        rollout_id,
        force_sync=rollout_id == args.num_rollout - 1,
    )
    if args.rollout_global_dataset:
        ray.get(rollout_manager.save.remote(rollout_id))


def _run_final_eval_if_needed(args: Namespace, pgs, actor_model, rollout_id: int, num_rollout_per_epoch):
    if not should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch):
        return

    logger.info("Starting delayed SGLang rollout manager for eval at rollout_id=%s", rollout_id)
    actor_model.clear_memory()

    eval_args = _clone_args(
        args,
        debug_train_only=False,
        offload_train=False,
        offload_rollout=False,
    )
    eval_rollout_manager, _ = create_rollout_manager(eval_args, pgs["rollout"])

    router_addr = ray.get(eval_rollout_manager.get_metrics_router_addr.remote())
    update_tracking_open_metrics(eval_args, router_addr)

    actor_model.set_rollout_manager(eval_rollout_manager)
    actor_model.update_weights()
    ray.get(eval_rollout_manager.eval.remote(rollout_id))
    ray.get(eval_rollout_manager.dispose.remote())


def train(args: Namespace):
    configure_logger()

    if not args.colocate:
        raise ValueError("train_sft_late_eval expects --colocate so final SGLang eval can reuse the 4 GPU bundle.")
    if args.debug_train_only:
        raise ValueError("Do not pass --debug-train-only; this driver manages train-only rollout internally.")

    # We keep the actor resident on GPU during SFT. SGLang is not created until
    # final eval, so the expensive colocate offload/onload path is unnecessary.
    args.offload_train = False
    args.offload_rollout = False

    pgs = create_placement_groups(args)
    init_tracking(args)

    train_rollout_args = _clone_args(
        args,
        debug_train_only=True,
        offload_train=False,
        offload_rollout=False,
    )
    train_rollout_manager, num_rollout_per_epoch = create_rollout_manager(train_rollout_args, pgs["rollout"])

    actor_model = _create_actor_model(args, pgs)
    train_rollout_args.start_rollout_id = args.start_rollout_id
    actor_model.set_rollout_manager(train_rollout_manager)
    if args.rollout_global_dataset:
        ray.get(train_rollout_manager.load.remote(args.start_rollout_id - 1))

    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        rollout_data_ref = ray.get(train_rollout_manager.generate.remote(rollout_id))
        ray.get(actor_model.async_train(rollout_id, rollout_data_ref))
        _save_if_needed(args, train_rollout_manager, actor_model, rollout_id, num_rollout_per_epoch)

    final_rollout_id = args.num_rollout - 1
    _run_final_eval_if_needed(args, pgs, actor_model, final_rollout_id, num_rollout_per_epoch)

    ray.get(train_rollout_manager.dispose.remote())
    finish_tracking(args)


if __name__ == "__main__":
    train(parse_args())
