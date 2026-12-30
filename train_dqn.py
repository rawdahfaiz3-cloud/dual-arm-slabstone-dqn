#!/usr/bin/env python3
"""Train the research-inspired DQN on the software contact environment."""
import argparse, csv, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from slabstone.environment import SlabstoneInstallationEnv
from slabstone.config import SimulationConfig, DQNConfig
from slabstone.rl.agent import DQNAgent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=60_000)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--checkpoint-every', type=int, default=1000)
    parser.add_argument('--output', type=Path, default=ROOT / 'models' / 'dqn_slabstone.pt')
    parser.add_argument('--csv', type=Path, default=ROOT / 'results' / 'training_log.csv')
    parser.add_argument('--device', default=None, help='cpu, mps, or cuda; default auto')
    args = parser.parse_args()
    env = SlabstoneInstallationEnv(SimulationConfig(seed=args.seed), seed=args.seed)
    cfg = DQNConfig(training_episodes=args.episodes)
    agent = DQNAgent(env.observation_size, env.action_size, cfg, seed=args.seed, device=args.device)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    recent = []
    with args.csv.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['episode','return','steps','success','epsilon','mean_loss'])
        writer.writeheader()
        for episode in range(1, args.episodes + 1):
            state = env.reset()
            total_reward = 0.0
            losses = []
            success = False
            steps = 0
            for steps in range(1, cfg.max_steps_per_episode + 1):
                action = agent.act(state, explore=True)
                next_state, reward, done, info = env.step(action)
                agent.remember(state, action, reward, next_state, done)
                loss = agent.learn()
                if loss is not None:
                    losses.append(loss)
                state = next_state
                total_reward += reward
                if done:
                    success = info['status'] == 'success'
                    break
            recent.append(1.0 if success else 0.0)
            recent = recent[-100:]
            mean_loss = sum(losses) / len(losses) if losses else float('nan')
            writer.writerow({'episode':episode, 'return':total_reward, 'steps':steps,
                             'success':int(success), 'epsilon':agent.epsilon(), 'mean_loss':mean_loss})
            if episode % 100 == 0 or episode == 1:
                f.flush()
                print(f"episode={episode}/{args.episodes} success@100={sum(recent)/len(recent):.3f} "
                      f"return={total_reward:.3f} steps={steps} epsilon={agent.epsilon():.3f}")
            if args.checkpoint_every > 0 and episode % args.checkpoint_every == 0:
                agent.save(args.output.with_name(f'{args.output.stem}_ep{episode}{args.output.suffix}'))
    agent.save(args.output)
    env.close()
    print(f"Saved model: {args.output}")
    print(f"Saved log: {args.csv}")

if __name__ == '__main__':
    main()
