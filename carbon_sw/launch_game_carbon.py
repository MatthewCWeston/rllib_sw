#!/usr/bin/env python3
"""
Interactive Pygame Launcher for `carbon_sw` (`CarbonOnnxPlayer` & `CarbonNashOnnxPlayer`)
on the unmodified `environments/SW_1v1_env.py` — zero Ray/JAX dependency required!

Controls (identical to `launch_game_MA.py`):
  - `o`: Cycle control mode (`0`: Human vs Human, `1`: Human vs Carbon AI, `2`: Carbon AI vs Carbon AI)
  - `p`: Pause / Resume
  - `r`: Restart episode
  - Player 0 keys: W (thrust), A/D (rotate), SPACE (fire), E (hyperspace)
  - Player 1 keys: UP (thrust), LEFT/RIGHT (rotate), RSHIFT/RETURN (fire), RCTRL (hyperspace)

Usage:
  python -m carbon_sw.launch_game_carbon --onnx carbon_sw/final_agent/actor.onnx
  python -m carbon_sw.launch_game_carbon --onnx carbon_sw/final_agent/actor.onnx \
      --partner-onnx carbon_sw/final_agent_fortress/actor.onnx --partner-weight 0.35
"""
import argparse
import json
import os
import sys
from collections import defaultdict

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
sys.path.insert(0, "/content/rllib_sw")

import numpy as np
import pygame
from PIL import ImageDraw

from carbon_sw.eval_python_official import _install_ray_stubs
from carbon_sw.export import CarbonNashOnnxPlayer, CarbonOnnxPlayer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="carbon_sw/final_agent/actor.onnx", help="Path to primary ONNX policy")
    ap.add_argument("--partner-onnx", default=None, help="Optional Nash partner ONNX policy")
    ap.add_argument("--partner-weight", type=float, default=0.35, help="Probability of sampling partner policy per episode")
    ap.add_argument("--greedy", action="store_true", help="Use argmax actions instead of exact joint24 sampling")
    ap.add_argument("--env-config", type=json.loads, default={"speed": 5, "ep_length": 4096, "aug_obs": True, "stochastic_hspace": True})
    args = ap.parse_args()

    _install_ray_stubs()
    from environments.SW_1v1_env import SW_1v1_env

    env = SW_1v1_env(args.env_config)
    ad = env.get_keymap()
    o, _ = env.reset()
    size = env.size

    def _build_player():
        if args.partner_onnx:
            return CarbonNashOnnxPlayer([args.onnx, args.partner_onnx], [1.0 - args.partner_weight, args.partner_weight], greedy=args.greedy)
        return CarbonOnnxPlayer(args.onnx, greedy=args.greedy)

    players = {0: _build_player(), 1: _build_player()}
    players[0].reset_state()
    players[1].reset_state()

    pygame.init()
    window = pygame.display.set_mode((size, size))
    pygame.display.set_caption("SpaceWar! — Carbon AI")
    clock = pygame.time.Clock()

    run = True
    paused = to_pause = restart = done = False
    agent_control = 1  # Default: Human (P0) vs Carbon AI (P1); press 'o' to cycle 0/1/2
    pause_key, override_key, restart_key = pygame.K_p, pygame.K_o, pygame.K_r

    a = {k: np.zeros_like(env.action_spaces[k].nvec) for k in env.action_spaces.keys()}
    total_rewards = defaultdict(lambda: 0.0)
    reset_acts = []
    rng = np.random.default_rng()

    while run:
        clock.tick(20)
        for k, act in reset_acts:
            a[k][act] = 0
        reset_acts = []
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                run = False
            elif event.type == pygame.KEYDOWN:
                key = event.key
                if key == pause_key:
                    to_pause = True
                elif key == override_key:
                    agent_control = (agent_control + 1) % 3
                elif key == restart_key:
                    restart = True
                for k in ad.keys():
                    if key in ad[k]:
                        x = ad[k][key]
                        a[k][x[0]] = x[1]
                        if x[2]:
                            reset_acts.append((k, x[0]))
            elif event.type == pygame.KEYUP:
                key = event.key
                for k in ad.keys():
                    if key in ad[k]:
                        x = ad[k][key]
                        a[k][x[0]] = ad[k]["default"]

        if not (done or paused):
            if agent_control >= 1:
                ks = sorted(list(a.keys()))
                for i in range(agent_control % 2, len(ks)):
                    a[ks[i]] = players[ks[i]].act(o[ks[i]], rng)
            o, r, term, trunc, _ = env.step(a)
            for k, v in r.items():
                total_rewards[k] += v
            im = env.render()
            d = ImageDraw.Draw(im)
            mode_lbl = ["Human vs Human", "Human(P0) vs Carbon(P1)", "Carbon vs Carbon"][agent_control]
            d.text((10, im.height - 60), f"Mode [o]: {mode_lbl}", (180, 255, 180))
            d.text((10, im.height - 40), f"Score: P0={total_rewards[0]:.1f}  P1={total_rewards[1]:.1f}", (255, 255, 255))
            raw_str = im.tobytes("raw", "RGBA")
            surf = pygame.image.fromstring(raw_str, (size, size), "RGBA")
            window.blit(surf, (0, 0))
            pygame.display.flip()
            done = term["__all__"] or trunc["__all__"]

        if to_pause:
            paused = not paused
            to_pause = False
        if restart:
            o, _ = env.reset()
            players[0].reset_state()
            players[1].reset_state()
            done = restart = False
            total_rewards = defaultdict(lambda: 0.0)


if __name__ == "__main__":
    main()
