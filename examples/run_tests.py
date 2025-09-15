#!/usr/bin/env python3
"""
Basic testing script for the hotel assistant model.
"""

import argparse
import sys
import os

# Add src to path for direct execution
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from hotel_assistant import HotelAssistantTester
from hotel_assistant.utils import check_gpu_availability


def main():
    parser = argparse.ArgumentParser(description="Test the hotel assistant model")
    parser.add_argument(
        "--model-path", 
        type=str, 
        required=True,
        help="Path to the fine-tuned model directory"
    )
    parser.add_argument(
        "--mode",
        choices=["recommendation", "search", "both"],
        default="both",
        help="Test mode to run"
    )
    parser.add_argument(
        "--verbose", 
        "-v", 
        action="store_true",
        help="Enable verbose output"
    )
    
    args = parser.parse_args()
    
    # Check GPU availability
    gpu_info = check_gpu_availability()
    print("🖥️  GPU Status:")
    print(f"   CUDA Available: {gpu_info['cuda_available']}")
    print(f"   GPU Count: {gpu_info['gpu_count']}")
    if gpu_info['gpu_names']:
        for gpu in gpu_info['gpu_names']:
            print(f"   GPU {gpu['device']}: {gpu['name']} ({gpu['memory_gb']}GB)")
    
    # Initialize tester
    print(f"\n🏨 Initializing Hotel Assistant Tester...")
    print(f"   Model Path: {args.model_path}")
    
    try:
        tester = HotelAssistantTester(args.model_path)
        tester.load_model()
        
        # Test queries
        test_queries = [
            "你好，你帮我找一家价格是700-800元的酒店呗，最好是4.5分以上的",
            "我想带女朋友找一家最低价格在200-300元的经济型酒店住宿",
            "找一家可以提供接机服务和舒适型酒店住的",
            "我需要一家有游泳池、健身房的高档型酒店，价格不超过1000元",
            "帮我找一家靠近地铁站的酒店，要有会议室和商务中心，评分4分以上"
        ]
        
        if args.mode in ["recommendation", "both"]:
            print("\n🎯 Testing Direct Recommendation Mode...")
            recommendation_success = 0
            
            for i, query in enumerate(test_queries, 1):
                print(f"\n--- Test {i}/{len(test_queries)} ---")
                print(f"Query: {query}")
                
                try:
                    response, hotels = tester.test_direct_recommendation(query)
                    
                    if hotels:
                        print(f"✅ Success! Recommended: {', '.join(hotels)}")
                        recommendation_success += 1
                    else:
                        print("❌ No hotels recommended")
                        
                    if args.verbose:
                        print(f"Full response: {response}")
                        
                except Exception as e:
                    print(f"❌ Error: {e}")
            
            rec_rate = recommendation_success / len(test_queries) * 100
            print(f"\n📊 Recommendation Success Rate: {rec_rate:.1f}% ({recommendation_success}/{len(test_queries)})")
        
        if args.mode in ["search", "both"]:
            print("\n🔍 Testing Search Parameter Generation Mode...")
            search_success = 0
            
            for i, query in enumerate(test_queries, 1):
                print(f"\n--- Test {i}/{len(test_queries)} ---")
                print(f"Query: {query}")
                
                try:
                    response, params = tester.test_search_generation(query)
                    
                    if params:
                        print(f"✅ Success! Parameters: {params}")
                        search_success += 1
                    else:
                        print("❌ No search parameters generated")
                        
                    if args.verbose:
                        print(f"Full response: {response}")
                        
                except Exception as e:
                    print(f"❌ Error: {e}")
            
            search_rate = search_success / len(test_queries) * 100
            print(f"\n📊 Search Generation Success Rate: {search_rate:.1f}% ({search_success}/{len(test_queries)})")
        
        if args.mode == "both":
            print("\n🏆 Overall Results:")
            print(f"   Recommendation Mode: {rec_rate:.1f}%")
            print(f"   Search Parameter Mode: {search_rate:.1f}%")
            overall = (rec_rate + search_rate) / 2
            print(f"   Overall Performance: {overall:.1f}%")
        
    except Exception as e:
        print(f"❌ Failed to run tests: {e}")
        sys.exit(1)
    
    print("\n✅ Testing completed!")


if __name__ == "__main__":
    main()