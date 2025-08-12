#!/usr/bin/env python3
"""
Benchmark different gamma values for delayed reward function.
Simple version that uses train.py CLI arguments directly.
"""
import os
import sys
import json
import subprocess
import time
import math
from pathlib import Path

def calculate_horizon(gamma, threshold=0.001):
    """Calculate horizon where gamma^t < threshold (effectively zero influence)"""
    return int(math.log(threshold) / math.log(gamma))

def run_gamma_experiment(gamma, horizon, csv_file, output_dir):
    """Run training with specific gamma/horizon and return results."""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    model_file = output_dir / f"gamma_{gamma}_h_{horizon}.pth"
    
    # Clean up existing files
    if model_file.exists():
        model_file.unlink()
    
    print(f"\n{'='*60}")
    print(f"🧪 Testing γ={gamma}, horizon={horizon}")
    print(f"{'='*60}")
    
    # Run training with gamma/horizon parameters
    cmd = [
        'python3.11', 'train.py',
        '--csv', csv_file,
        '--window', '1024',
        '--hidden', '512',
        '--batch-size', '1024', 
        '--lr', '0.002',
        '--epochs', '15',  # Full training
        '--gamma', str(gamma),
        '--horizon', str(horizon),
        '--output', str(model_file)
    ]
    
    start_time = time.time()
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)  # 20min timeout
        
        if result.returncode != 0:
            print(f"❌ Training failed: {result.stderr}")
            return None
            
        # Extract correlation from output
        output_lines = result.stdout.split('\n')
        best_corr = None
        
        for line in output_lines:
            if 'Best correlation:' in line:
                try:
                    best_corr = float(line.split(':')[-1].strip())
                    break
                except:
                    pass
                    
        # Fallback: extract from epoch lines
        if best_corr is None:
            max_corr = -1
            for line in output_lines:
                if 'val_corr=' in line:
                    try:
                        corr_part = line.split('val_corr=')[1].split(',')[0]
                        corr = float(corr_part)
                        max_corr = max(max_corr, corr)
                    except:
                        pass
            best_corr = max_corr if max_corr > -1 else None
        
        training_time = time.time() - start_time
        
        print(f"✅ γ={gamma}: {best_corr:.4f} correlation ({training_time/60:.1f}min)")
        
        return {
            'gamma': gamma,
            'horizon': horizon,
            'correlation': best_corr,
            'training_time_min': training_time / 60,
            'effective_horizon': sum(gamma**i for i in range(horizon)),
            'decay_at_end': gamma**horizon
        }
        
    except subprocess.TimeoutExpired:
        print(f"❌ γ={gamma} timed out")
        return None
    except Exception as e:
        print(f"❌ γ={gamma} error: {e}")
        return None

def main():
    if len(sys.argv) < 2:
        print("Usage: python benchmark_gamma_simple.py <csv_file> [output_dir]")
        sys.exit(1)
    
    csv_file = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "gamma_benchmark"
    
    # Gamma values to test - with calculated horizons (99.9% decay threshold)
    gammas = [0.99, 0.995, 0.998, 0.999, 0.9995, 0.9998, 0.9999]
    gamma_configs = []
    
    print("📊 Calculated horizons for 99.9% decay (capped at 2000 for computation):")
    for gamma in gammas:
        horizon_calc = calculate_horizon(gamma, 0.001)
        horizon = min(horizon_calc, 2000)  # Cap for computational feasibility
        hours = horizon / 60
        effective = sum(gamma**i for i in range(min(horizon, 1000)))  # Cap for calculation
        gamma_configs.append((gamma, horizon))
        cap_note = " (CAPPED)" if horizon_calc > 2000 else ""
        print(f"   γ={gamma:6} → {horizon:5} steps ({hours:5.1f}h, eff={effective:5.1f}){cap_note}")
    print()
    
    print(f"🚀 Benchmarking {len(gamma_configs)} gamma configurations")
    print(f"📁 Data: {csv_file}")
    print(f"📂 Output: {output_dir}")
    print(f"⏱️  Estimated time: {len(gamma_configs) * 25} minutes")
    
    results = []
    
    for i, (gamma, horizon) in enumerate(gamma_configs, 1):
        print(f"\n[{i}/{len(gamma_configs)}] Starting experiment...")
        result = run_gamma_experiment(gamma, horizon, csv_file, output_dir)
        if result:
            results.append(result)
    
    # Save and analyze results
    results_file = Path(output_dir) / 'gamma_benchmark_results.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print("🏆 GAMMA BENCHMARK RESULTS")
    print(f"{'='*60}")
    
    if results:
        # Sort by correlation
        results.sort(key=lambda x: x['correlation'] or -1, reverse=True)
        
        print(f"{'Rank':<5} {'Gamma':<7} {'Horizon':<8} {'Correlation':<12} {'Eff.Steps':<10} {'Time(min)'}")
        print("-" * 70)
        
        for i, r in enumerate(results, 1):
            corr = r['correlation']
            eff_steps = r['effective_horizon']
            time_min = r['training_time_min']
            
            print(f"{i:<5} {r['gamma']:<7} {r['horizon']:<8} {corr:<12.4f} {eff_steps:<10.1f} {time_min:<.1f}")
        
        best = results[0]
        baseline_idx = next((i for i, r in enumerate(results) if r['gamma'] == 0.90), None)
        baseline_corr = results[baseline_idx]['correlation'] if baseline_idx is not None else None
        
        improvement = ""
        if baseline_corr and best['correlation'] > baseline_corr:
            pct_gain = ((best['correlation'] - baseline_corr) / baseline_corr) * 100
            improvement = f" (+{pct_gain:.1f}% vs baseline)"
        
        print(f"\n🥇 Best: γ={best['gamma']}, horizon={best['horizon']} → {best['correlation']:.4f}{improvement}")
        print(f"💡 Effective horizon: {best['effective_horizon']:.1f} steps")
        
        # Analysis
        short_term = [r for r in results if r['gamma'] <= 0.80]
        long_term = [r for r in results if r['gamma'] >= 0.95]
        
        if short_term:
            best_short = max(short_term, key=lambda x: x['correlation'])
            print(f"🔥 Best short-term: γ={best_short['gamma']} → {best_short['correlation']:.4f}")
            
        if long_term:
            best_long = max(long_term, key=lambda x: x['correlation'])
            print(f"🎯 Best long-term: γ={best_long['gamma']} → {best_long['correlation']:.4f}")
    
    else:
        print("❌ No successful experiments")
    
    print(f"\n📊 Detailed results: {results_file}")
    print(f"💾 Models saved in: {output_dir}/")

if __name__ == '__main__':
    main()