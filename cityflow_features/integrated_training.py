#!/usr/bin/env python3
"""
Integrated CityFlow Training Pipeline
=====================================
Runs the full training environment with:
- Dataset generation (V2X datagrams with attacks)
- DQN traffic signal control
- Signal characterization & reward calculation
- Factor normalization for operational metrics
"""

import json
import random
from pathlib import Path

import numpy as np

from cityflow_features.training_env import TrafficSignalEnv, MockTrafficSimulator
from cityflow_features.signal_characterization import SignalCharacterization
from cityflow_features.reward_calculator import RewardCalculator
from cityflow_features.congestion_state_space import CongestionStateSpace
from cityflow_features.object_closure_parameters import ObjectClosureParameters
from cityflow_features.traffic_control_algorithm import TrafficControlAlgorithm
from cityflow_features.v2x_communication import V2XCommunication
from cityflow_features.v2v_communication import V2VCommunication
from cityflow_features.factor_normalization import (
    normalize_operational_record,
    default_normalizers,
    FactorNormalizer,
    PEOPLE_MANAGEMENT_FACTORS,
    SOFTWARE_FACTORS,
    HARDWARE_FACTORS,
)


# Try to import DQN from the controller module
try:
    from cityflow_features.dqn_controller import DQNController, DQNConfig
    HAS_DQN = True
except ImportError:
    HAS_DQN = False


class IntegratedCityFlowEnv:
    """Full CityFlow environment with all features."""
    
    def __init__(self, 
                 num_intersections=10,
                 num_phases=4,
                 max_steps=3600,
                 sim_dt=1.0,
                 min_green_steps=3,
                 seed=42,
                 use_dqn=False,
                 dqn_threads=4,
                 attack_rate=0.0):
        self.num_intersections = num_intersections
        self.num_phases = num_phases
        self.max_steps = max_steps
        self.sim_dt = sim_dt
        self.min_green_steps = min_green_steps
        self.seed = seed
        self.use_dqn = use_dqn and HAS_DQN
        self.dqn_threads = dqn_threads
        self.attack_rate = attack_rate
        
        # Base environment
        self.env = TrafficSignalEnv(
            num_intersections=num_intersections,
            num_phases=num_phases,
            max_steps=max_steps,
            sim_dt=sim_dt,
            min_green_steps=min_green_steps,
            seed=seed,
        )
        
        # Additional feature modules
        self.congestion_space = CongestionStateSpace()
        self.closure_params = ObjectClosureParameters()
        self.control_algo = TrafficControlAlgorithm()
        self.v2x = V2XCommunication()
        self.v2v = V2VCommunication()
        
        # Normalization
        self.normalizers = default_normalizers()
        
        # DQN controller
        self.dqn_controller = None
        if self.use_dqn:
            dqn_config = DQNConfig(
                num_threads=dqn_threads,
                state_dim=12,
                action_dim=num_phases,
                hidden_dim=64,
                learning_rate=1e-3,
                gamma=0.95,
                epsilon=0.1,
                epsilon_decay=0.995,
                epsilon_min=0.01,
                buffer_size=10000,
                batch_size=32,
                target_update_freq=100,
            )
            self.dqn_controller = DQNController(dqn_config, num_intersections, np.random.default_rng(seed))
        
        # Episode tracking
        self.episode_metrics = {
            'total_reward': 0.0,
            'total_cleared': 0,
            'phase_changes': 0,
            'attacks_detected': 0,
            'v2x_messages': 0,
            'v2v_messages': 0,
            'normalization_scores': [],
        }
        
        # V2X/V2V state
        self.v2x_enabled = True
        self.v2v_enabled = True
    
    def reset(self):
        """Reset all components."""
        obs, info = self.env.reset(seed=self.seed)
        
        # Reset additional modules
        self.congestion_space = CongestionStateSpace()
        self.closure_params = ObjectClosureParameters()
        self.control_algo = TrafficControlAlgorithm()
        self.v2x = V2XCommunication()
        self.v2v = V2VCommunication()
        
        # Reset episode metrics
        self.episode_metrics = {
            'total_reward': 0.0,
            'total_cleared': 0,
            'phase_changes': 0,
            'attacks_detected': 0,
            'v2x_messages': 0,
            'v2v_messages': 0,
            'normalization_scores': [],
        }
        
        return obs, info
    
    def _generate_v2x_state(self, step):
        """Simulate V2X datagram state for this step."""
        # Simulate attack injection based on attack_rate
        attack_injected = random.random() < self.attack_rate
        attack_type = "none"
        if attack_injected:
            attack_type = random.choice(["jamming", "wormhole", "tamper", "replay_burst", "dos"])
            self.episode_metrics['attacks_detected'] += 1
        
        # Simulate V2X communication
        v2x_msg = {
            'step': step,
            'attack_injected': attack_injected,
            'attack_type': attack_type,
            'latency_ms': random.uniform(1, 50) if not attack_injected else random.uniform(50, 200),
            'valid': not attack_injected or random.random() > 0.5,
        }
        
        # Simulate V2V communication
        v2v_msg = {
            'step': step,
            'vehicles_in_range': random.randint(5, 30),
            'collision_warnings': random.randint(0, 3) if attack_injected else 0,
        }
        
        self.episode_metrics['v2x_messages'] += 1
        self.episode_metrics['v2v_messages'] += 1
        
        return v2x_msg, v2v_msg
    
    def _compute_normalization(self, step, v2x_msg, v2v_msg, env_info):
        """Compute operational normalization scores."""
        # Extract factors from environment state
        per_int = env_info.get('per_intersection', {})
        total_stopped = sum(v.get('stopped', 0) for v in per_int.values())
        total_cleared = sum(v.get('cleared_step', 0) for v in per_int.values())
        avg_queue = sum(v.get('components', {}).get('queue_pressure', 0) for v in per_int.values()) / max(1, len(per_int))
        
        # Build operational record
        record = {
            'staffing_coverage': min(1.0, 1.0 - self.attack_rate),
            'workload_ratio': min(2.0, avg_queue * 2 + 0.5),
            'skill_match': 1.0 - (self.episode_metrics['attacks_detected'] / max(1, step) * 0.5),
            'team_retention_rate': 0.9,
            'service_availability': 1.0 if v2x_msg['valid'] else 0.5,
            'latency_ms': v2x_msg['latency_ms'],
            'error_rate': 0.0 if v2x_msg['valid'] else 0.1,
            'throughput_rps': total_cleared * 10,
            'hardware_availability': 0.95,
            'cpu_utilization_pct': min(100, avg_queue * 100 + 20),
            'memory_utilization_pct': min(100, 50 + v2v_msg['vehicles_in_range']),
            'temperature_c': 25 + self.attack_rate * 20,
        }
        
        result = normalize_operational_record(record)
        
        # Extract composite scores
        composite = {}
        for group, scores in result.items():
            composite[f'{group}_composite'] = scores['composite']
            composite[f'{group}_factors_used'] = scores['factors_used']
        
        self.episode_metrics['normalization_scores'].append(composite)
        return composite
    
    def step(self, action):
        """Execute one step with all features."""
        # Apply min-green enforcement (same as base env)
        applied = []
        for i, req in enumerate(action):
            req = int(req) % self.num_phases
            if req != self.env._current_phase[i] and \
                    self.env._phase_hold_steps[i] < self.min_green_steps:
                applied.append(self.env._current_phase[i])
            else:
                if req != self.env._current_phase[i]:
                    self.env._episode_phase_changes += 1
                applied.append(req)
                self.env._phase_hold_steps[i] = 0
        
        # Advance simulator
        self.env.simulator.step(applied, dt=self.env.sim_dt)
        self.env._step_count += 1
        
        # V2X/V2V simulation
        v2x_msg, v2v_msg = self._generate_v2x_state(self.env._step_count)
        
        # Update phase bookkeeping & record observations
        total_reward = 0.0
        per_intersection_info = {}
        
        for i, iid in enumerate(self.env._intersection_ids):
            self.env._current_phase[i] = applied[i]
            self.env._phase_hold_steps[i] += 1
            
            state = self.env.simulator.get_intersection_state(iid)
            self.env.signal_char.record_signal_state(
                iid,
                phase_index=state['phase_index'],
                duration=self.env._phase_hold_steps[i] * self.env.sim_dt,
                vehicle_count_ns=state['vehicles_ns'],
                vehicle_count_ew=state['vehicles_ew'],
            )
            
            cleared_step = state.get('cleared_step', 0)
            self.env._episode_cleared[i] += cleared_step
            self.env._episode_cleared_total += cleared_step
            
            obs_i = self.env.signal_char.get_observation_space(iid)
            result = self.env.reward_calc.compute(
                iid, obs_i,
                cleared_vehicles=state['cleared_total'],
                stopped_vehicles=state['stopped'],
                sim_dt=self.env.sim_dt,
            )
            total_reward += result['reward']
            
            per_intersection_info[iid] = {
                'reward': result['reward'],
                'components': result['components'],
                'cleared': state['cleared_total'],
                'cleared_step': cleared_step,
                'stopped': state['stopped'],
                'phase': state['phase_index'],
            }
        
        # DQN control if enabled
        dqn_result = None
        if self.dqn_controller:
            # Prepare arrivals
            arrivals = [state['vehicles_ns'] + state['vehicles_ew'] 
                       for state in [self.env.simulator.get_intersection_state(iid) 
                                    for iid in self.env._intersection_ids]]
            
            queues = [s['vehicles_ns'] + s['vehicles_ew'] 
                     for s in [self.env.simulator.get_intersection_state(iid) 
                              for iid in self.env._intersection_ids]]
            
            dqn_result = self.dqn_controller.update(
                queues=queues,
                arrivals=arrivals,
                capacity=1.0,
                latency_ms=v2x_msg['latency_ms'],
                channel_load=0.3,
                attack_injected=v2x_msg['attack_injected'],
                valid=v2x_msg['valid'],
                step=self.env._step_count,
            )
        
        # Compute normalization scores
        env_info = {
            'step': self.env._step_count,
            'phase_changes': self.env._episode_phase_changes,
            'per_intersection': per_intersection_info,
        }
        normalization = self._compute_normalization(
            self.env._step_count, v2x_msg, v2v_msg, env_info
        )
        
        # Congestion state
        congestion_states = {}
        for i, iid in enumerate(self.env._intersection_ids):
            state = self.env.simulator.get_intersection_state(iid)
            vehicles = state['vehicles_ns'] + state['vehicles_ew']
            # Normalize to 0-1 range
            congestion_value = min(1.0, vehicles / 100.0)
            cstate = self.congestion_space.update_state(congestion_value)
            congestion_states[iid] = {
                'state': cstate,
                'state_name': self.congestion_space.get_state_name(cstate),
                'value': congestion_value,
            }
        
        # Safety closure check
        closure_events = []
        for i, iid in enumerate(self.env._intersection_ids):
            state = self.env.simulator.get_intersection_state(iid)
            vehicles = state['vehicles_ns'] + state['vehicles_ew']
            if vehicles > 80:  # High density threshold
                # Check safety with simulated parameters
                safe = self.closure_params.check_safety_constraint(
                    vehicle_gap=1.0,  # Simplified - close proximity
                    relative_speed=5.0,
                    max_speed=15.0
                )
                if not safe:
                    gap = 1.0
                    collision = self.closure_params.detect_collision(gap)
                    closure_events.append({
                        'intersection': iid,
                        'vehicles': vehicles,
                        'safe': safe,
                        'collision': collision,
                    })
        
        # Build observation
        obs = self.env._build_observation()
        
        # Add enhanced info
        terminated = False
        truncated = self.env._step_count >= self.max_steps
        
        activity = {
            'total_cleared': self.env._episode_cleared_total,
            'avg_cleared_per_step': (
                self.env._episode_cleared_total / self.env._step_count
                if self.env._step_count else 0.0
            ),
            'cleared_per_intersection': {
                iid: self.env._episode_cleared[i]
                for i, iid in enumerate(self.env._intersection_ids)
            },
        }
        
        info = {
            'step': self.env._step_count,
            'phase_changes': self.env._episode_phase_changes,
            'per_intersection': per_intersection_info,
            'activity': activity,
            'signal_metrics': self.env.signal_char.get_metrics(),
            'reward_metrics': self.env.reward_calc.get_metrics(),
            'congestion_states': congestion_states,
            'closure_events': closure_events,
            'v2x_state': v2x_msg,
            'v2v_state': v2v_msg,
            'normalization': normalization,
            'dqn_result': dqn_result,
        }
        
        self.episode_metrics['total_reward'] += total_reward
        self.episode_metrics['total_cleared'] += sum(v['cleared_step'] for v in per_intersection_info.values())
        self.episode_metrics['phase_changes'] = self.env._episode_phase_changes
        
        return obs, total_reward, terminated, truncated, info
    
    def render(self, mode='human'):
        self.env.render(mode)
    
    def close(self):
        if self.dqn_controller:
            self.dqn_controller.shutdown()
        self.env.close()
    
    def get_action_space(self):
        return self.env.get_action_space()
    
    def get_observation_space(self):
        return self.env.get_observation_space()


def run_integrated_episode(
    num_intersections=10,
    max_steps=100,
    attack_rate=0.1,
    use_dqn=False,
    dqn_threads=4,
    seed=42,
    render_every=10
):
    """Run a full integrated episode."""
    
    print("=" * 70)
    print("INTEGRATED CITYFLOW TRAINING EPISODE")
    print("=" * 70)
    print(f"Intersections: {num_intersections}")
    print(f"Max steps: {max_steps}")
    print(f"Attack rate: {attack_rate}")
    print(f"DQN enabled: {use_dqn and HAS_DQN}")
    print(f"DQN threads: {dqn_threads}")
    print(f"Seed: {seed}")
    print("=" * 70)
    
    env = IntegratedCityFlowEnv(
        num_intersections=num_intersections,
        max_steps=max_steps,
        attack_rate=attack_rate,
        use_dqn=use_dqn,
        dqn_threads=dqn_threads,
        seed=seed,
    )
    
    obs, info = env.reset()
    print(f"\nReset complete. Initial obs keys: {list(obs.keys())[:3]}...")
    print(f"Action space: {env.get_action_space()}")
    print(f"Observation space per intersection: {list(env.get_observation_space()['per_intersection'].keys())}")
    
    rng = random.Random(123)
    episode_return = 0.0
    step_count = 0
    done = False
    
    while not done:
        # Random action for demo (replace with your policy)
        action = [rng.randint(0, env.num_phases - 1)
                  for _ in range(env.num_intersections)]
        
        obs, reward, terminated, truncated, info = env.step(action)
        episode_return += reward
        step_count += 1
        
        if step_count % render_every == 0 or truncated:
            env.render()
            # Print enhanced info
            if 'normalization' in info:
                norm = info['normalization']
                print(f"  Normalization: pm={norm.get('people_management_composite', 0):.3f} "
                      f"sw={norm.get('software_composite', 0):.3f} "
                      f"hw={norm.get('hardware_composite', 0):.3f}")
            if 'congestion_states' in info:
                states = info['congestion_states']
                print(f"  Congestion: {[s['state_name'] for s in states.values()]}")
            if info.get('closure_events'):
                print(f"  Closure events: {len(info['closure_events'])}")
            if info.get('v2x_state', {}).get('attack_injected'):
                print(f"  ATTACK: {info['v2x_state']['attack_type']}")
            if info.get('dqn_result'):
                dqn = info['dqn_result']
                print(f"  DQN: epsilon={dqn.get('epsilon', 0):.4f} switches={dqn.get('switches', 0)} "
                      f"reward={dqn.get('reward', 0):.2f}")
        
        done = terminated or truncated
    
    env.close()
    
    print("\n" + "=" * 70)
    print("EPISODE SUMMARY")
    print("=" * 70)
    print(f"Steps: {step_count}")
    print(f"Total Return: {episode_return:.3f}")
    print(f"Phase Changes: {env.episode_metrics['phase_changes']}")
    print(f"Attacks Detected: {env.episode_metrics['attacks_detected']}")
    print(f"V2X Messages: {env.episode_metrics['v2x_messages']}")
    print(f"V2V Messages: {env.episode_metrics['v2v_messages']}")
    print(f"Total Cleared: {env.episode_metrics['total_cleared']}")
    
    # Print normalization summary
    if env.episode_metrics['normalization_scores']:
        norms = env.episode_metrics['normalization_scores']
        avg_pm = sum(n.get('people_management_composite', 0) for n in norms) / len(norms)
        avg_sw = sum(n.get('software_composite', 0) for n in norms) / len(norms)
        avg_hw = sum(n.get('hardware_composite', 0) for n in norms) / len(norms)
        print(f"Avg Normalization - PM: {avg_pm:.3f}, SW: {avg_sw:.3f}, HW: {avg_hw:.3f}")
    
    return env.episode_metrics


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description="Integrated CityFlow Training")
    parser.add_argument("--intersections", type=int, default=10)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--attack-rate", type=float, default=0.1)
    parser.add_argument("--dqn", action="store_true")
    parser.add_argument("--dqn-threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--render-every", type=int, default=10)
    args = parser.parse_args()
    
    if args.dqn and not HAS_DQN:
        print("WARNING: DQN requested but not available (need dataset_ module)")
    
    metrics = run_integrated_episode(
        num_intersections=args.intersections,
        max_steps=args.steps,
        attack_rate=args.attack_rate,
        use_dqn=args.dqn,
        dqn_threads=args.dqn_threads,
        seed=args.seed,
        render_every=args.render_every,
    )