#!/usr/bin/env python3
"""
Comprehensive benchmark script for the hotel assistant model.
"""

import argparse
import sys
import os
import time
import json
from statistics import mean, stdev

# Add src to path for direct execution
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from hotel_assistant import HotelAssistantTester
from hotel_assistant.utils import check_gpu_availability, estimate_memory_requirements


def run_performance_benchmark(tester, test_queries, num_runs=3):
    """Run performance benchmark tests."""
    print(f"\n⚡ Performance Benchmark ({num_runs} runs per query)")
    print("="*60)
    
    recommendation_times = []
    search_times = []
    
    for i, query in enumerate(test_queries, 1):
        print(f"\nBenchmarking Query {i}: {query[:50]}...")
        
        # Benchmark recommendation mode
        rec_run_times = []
        for run in range(num_runs):
            start_time = time.time()
            try:
                _, _ = tester.test_direct_recommendation(query)
                run_time = time.time() - start_time
                rec_run_times.append(run_time)
            except Exception as e:
                print(f"  ❌ Recommendation run {run+1} failed: {e}")
                continue
        
        if rec_run_times:
            avg_rec_time = mean(rec_run_times)
            recommendation_times.extend(rec_run_times)
            print(f"  🎯 Recommendation: {avg_rec_time:.2f}s (±{stdev(rec_run_times):.2f}s)")
        
        # Benchmark search mode
        search_run_times = []
        for run in range(num_runs):
            start_time = time.time()
            try:
                _, _ = tester.test_search_generation(query)
                run_time = time.time() - start_time
                search_run_times.append(run_time)
            except Exception as e:
                print(f"  ❌ Search run {run+1} failed: {e}")
                continue
        
        if search_run_times:
            avg_search_time = mean(search_run_times)
            search_times.extend(search_run_times)
            print(f"  🔍 Search: {avg_search_time:.2f}s (±{stdev(search_run_times):.2f}s)")
    
    # Overall performance stats
    print(f"\n📊 Overall Performance Statistics:")
    if recommendation_times:
        print(f"  Recommendation Mode:")
        print(f"    Average: {mean(recommendation_times):.2f}s")
        print(f"    Min: {min(recommendation_times):.2f}s")
        print(f"    Max: {max(recommendation_times):.2f}s")
        print(f"    Std Dev: {stdev(recommendation_times):.2f}s")
    
    if search_times:
        print(f"  Search Mode:")
        print(f"    Average: {mean(search_times):.2f}s")
        print(f"    Min: {min(search_times):.2f}s")
        print(f"    Max: {max(search_times):.2f}s")
        print(f"    Std Dev: {stdev(search_times):.2f}s")
    
    return {
        "recommendation_times": recommendation_times,
        "search_times": search_times
    }


def run_accuracy_benchmark(tester, test_queries):
    """Run accuracy benchmark tests."""
    print(f"\n🎯 Accuracy Benchmark")
    print("="*60)
    
    results = {
        "recommendation": {"success": 0, "total": 0, "details": []},
        "search": {"success": 0, "total": 0, "details": []}
    }
    
    for i, query in enumerate(test_queries, 1):
        print(f"\nTesting Query {i}: {query[:50]}...")
        
        # Test recommendation accuracy
        try:
            response, hotels = tester.test_direct_recommendation(query)
            results["recommendation"]["total"] += 1
            
            if hotels:
                results["recommendation"]["success"] += 1
                print(f"  ✅ Recommendation: Found {len(hotels)} hotels")
                results["recommendation"]["details"].append({
                    "query": query,
                    "success": True,
                    "hotels_found": len(hotels),
                    "hotels": hotels
                })
            else:
                print(f"  ❌ Recommendation: No hotels found")
                results["recommendation"]["details"].append({
                    "query": query,
                    "success": False,
                    "hotels_found": 0,
                    "response": response
                })
        except Exception as e:
            print(f"  ❌ Recommendation error: {e}")
            results["recommendation"]["total"] += 1
            results["recommendation"]["details"].append({
                "query": query,
                "success": False,
                "error": str(e)
            })
        
        # Test search parameter accuracy
        try:
            response, params = tester.test_search_generation(query)
            results["search"]["total"] += 1
            
            if params:
                results["search"]["success"] += 1
                print(f"  ✅ Search: Found {len(params)} parameters")
                
                # Validate parameters
                validation = tester.validate_search_params(params, query)
                valid_params = sum(1 for v in validation.values() if v)
                total_params = len(validation)
                
                results["search"]["details"].append({
                    "query": query,
                    "success": True,
                    "params_found": len(params),
                    "params": params,
                    "validation": validation,
                    "valid_ratio": valid_params / total_params if total_params > 0 else 0
                })
            else:
                print(f"  ❌ Search: No parameters found")
                results["search"]["details"].append({
                    "query": query,
                    "success": False,
                    "params_found": 0,
                    "response": response
                })
        except Exception as e:
            print(f"  ❌ Search error: {e}")
            results["search"]["total"] += 1
            results["search"]["details"].append({
                "query": query,
                "success": False,
                "error": str(e)
            })
    
    # Calculate accuracy rates
    rec_accuracy = results["recommendation"]["success"] / results["recommendation"]["total"] * 100 if results["recommendation"]["total"] > 0 else 0
    search_accuracy = results["search"]["success"] / results["search"]["total"] * 100 if results["search"]["total"] > 0 else 0
    
    print(f"\n📊 Accuracy Results:")
    print(f"  Recommendation Accuracy: {rec_accuracy:.1f}% ({results['recommendation']['success']}/{results['recommendation']['total']})")
    print(f"  Search Parameter Accuracy: {search_accuracy:.1f}% ({results['search']['success']}/{results['search']['total']})")
    
    return results


def save_benchmark_results(results, output_file):
    """Save benchmark results to JSON file."""
    print(f"\n💾 Saving results to {output_file}")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"✅ Results saved successfully!")


def main():
    parser = argparse.ArgumentParser(description="Comprehensive benchmark for hotel assistant model")
    parser.add_argument(
        "--model-path", 
        type=str, 
        required=True,
        help="Path to the fine-tuned model directory"
    )
    parser.add_argument(
        "--performance-runs",
        type=int,
        default=3,
        help="Number of runs for performance benchmark"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="benchmark_results.json",
        help="Output file for benchmark results"
    )
    parser.add_argument(
        "--skip-performance",
        action="store_true",
        help="Skip performance benchmark"
    )
    
    args = parser.parse_args()
    
    print("🏨" + "="*60 + "🏨")
    print("        Hotel Assistant Model - Comprehensive Benchmark")
    print("🏨" + "="*60 + "🏨")
    
    # System information
    gpu_info = check_gpu_availability()
    memory_info = estimate_memory_requirements(args.model_path)
    
    print(f"\n🖥️  System Information:")
    print(f"   CUDA Available: {gpu_info['cuda_available']}")
    print(f"   GPU Count: {gpu_info['gpu_count']}")
    if gpu_info['gpu_names']:
        for gpu in gpu_info['gpu_names']:
            print(f"   GPU {gpu['device']}: {gpu['name']} ({gpu['memory_gb']}GB)")
    
    print(f"\n🧠 Model Information:")
    print(f"   Model Path: {args.model_path}")
    print(f"   Estimated Parameters: {memory_info['estimated_params']}")
    print(f"   Estimated Memory: {memory_info['estimated_memory_gb']}GB")
    
    # Initialize tester
    print(f"\n🔧 Loading model...")
    try:
        tester = HotelAssistantTester(args.model_path)
        tester.load_model()
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        sys.exit(1)
    
    # Test queries
    test_queries = [
        "你好，你帮我找一家价格是700-800元的酒店呗，最好是4.5分以上的",
        "我想带女朋友找一家最低价格在200-300元的经济型酒店住宿",
        "找一家可以提供接机服务和舒适型酒店住的",
        "我需要一家有游泳池、健身房的高档型酒店，价格不超过1000元",
        "帮我找一家靠近地铁站的酒店，要有会议室和商务中心，评分4分以上",
        "推荐一家豪华型酒店，要有桑拿和SPA，价格在1500元左右",
        "找一家经济型酒店，要有免费WiFi和早餐服务",
        "我需要一家舒适型酒店，靠近机场，有接机服务"
    ]
    
    benchmark_results = {
        "model_path": args.model_path,
        "test_queries": test_queries,
        "system_info": {
            "gpu_info": gpu_info,
            "memory_info": memory_info
        },
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    
    # Run accuracy benchmark
    accuracy_results = run_accuracy_benchmark(tester, test_queries)
    benchmark_results["accuracy"] = accuracy_results
    
    # Run performance benchmark
    if not args.skip_performance:
        performance_results = run_performance_benchmark(tester, test_queries, args.performance_runs)
        benchmark_results["performance"] = performance_results
    
    # Save results
    save_benchmark_results(benchmark_results, args.output)
    
    print(f"\n🏆 Benchmark completed successfully!")
    print(f"📊 Results saved to: {args.output}")


if __name__ == "__main__":
    main()