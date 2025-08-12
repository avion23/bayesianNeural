#!/bin/bash

# Gamma benchmark runner
# Run this offline to test optimal gamma values

echo "🚀 Starting gamma benchmark..."
echo "⏱️  Expected runtime: ~3 hours"
echo ""

# Create output directory
mkdir -p gamma_results

# Run the benchmark
python3.11 benchmark_gamma_simple.py btc_training_fixed.csv gamma_results

echo ""
echo "✅ Benchmark complete!"
echo "📊 Check gamma_results/gamma_benchmark_results.json for results"