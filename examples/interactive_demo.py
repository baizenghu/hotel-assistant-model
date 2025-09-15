#!/usr/bin/env python3
"""
Interactive demo for the hotel assistant model.
"""

import argparse
import sys
import os

# Add src to path for direct execution
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from hotel_assistant import HotelAssistantTester
from hotel_assistant.utils import format_hotel_response


def print_banner():
    """Print welcome banner."""
    print("🏨" + "="*60 + "🏨")
    print("        Hotel Assistant Model - Interactive Demo")
    print("🏨" + "="*60 + "🏨")
    print()


def print_help():
    """Print help information."""
    print("\n📖 Available Commands:")
    print("  help     - Show this help message")
    print("  quit     - Exit the demo")
    print("  mode     - Switch between recommendation/search modes")
    print("  example  - Show example queries")
    print("  clear    - Clear the screen")
    print()
    print("💡 Just type your hotel query to get started!")


def print_examples():
    """Print example queries."""
    print("\n💡 Example Queries:")
    examples = [
        "你好，你帮我找一家价格是700-800元的酒店呗，最好是4.5分以上的",
        "我想带女朋友找一家最低价格在200-300元的经济型酒店住宿",
        "找一家可以提供接机服务和舒适型酒店住的",
        "我需要一家有游泳池、健身房的高档型酒店，价格不超过1000元",
        "帮我找一家靠近地铁站的酒店，要有会议室和商务中心"
    ]
    
    for i, example in enumerate(examples, 1):
        print(f"  {i}. {example}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Interactive demo for hotel assistant model")
    parser.add_argument(
        "--model-path", 
        type=str, 
        required=True,
        help="Path to the fine-tuned model directory"
    )
    parser.add_argument(
        "--mode",
        choices=["recommendation", "search"],
        default="recommendation",
        help="Default mode for the demo"
    )
    
    args = parser.parse_args()
    
    print_banner()
    
    # Initialize tester
    print("🔧 Loading model...")
    try:
        tester = HotelAssistantTester(args.model_path)
        tester.load_model()
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        sys.exit(1)
    
    current_mode = args.mode
    print(f"🎯 Current mode: {current_mode}")
    print_help()
    
    while True:
        try:
            # Get user input
            user_input = input(f"\n[{current_mode}] 🏨 Your query: ").strip()
            
            if not user_input:
                continue
            
            # Handle commands
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Thanks for using Hotel Assistant Demo!")
                break
            
            elif user_input.lower() == 'help':
                print_help()
                continue
            
            elif user_input.lower() == 'mode':
                current_mode = "search" if current_mode == "recommendation" else "recommendation"
                print(f"🔄 Switched to {current_mode} mode")
                continue
            
            elif user_input.lower() == 'example':
                print_examples()
                continue
            
            elif user_input.lower() == 'clear':
                os.system('clear' if os.name == 'posix' else 'cls')
                print_banner()
                print(f"🎯 Current mode: {current_mode}")
                continue
            
            # Process hotel query
            print(f"\n🤖 Processing query in {current_mode} mode...")
            
            try:
                if current_mode == "recommendation":
                    response, hotels = tester.test_direct_recommendation(user_input)
                    
                    if hotels:
                        print(f"\n✅ Recommended Hotels:")
                        for i, hotel in enumerate(hotels, 1):
                            print(f"   {i}. {hotel}")
                        print(f"\n📝 Full Response: {response}")
                    else:
                        print(f"\n⚠️  No specific hotels found in response")
                        print(f"📝 Response: {response}")
                
                else:  # search mode
                    response, params = tester.test_search_generation(user_input)
                    
                    if params:
                        print(f"\n✅ Extracted Search Parameters:")
                        for key, value in params.items():
                            print(f"   {key}: {value}")
                        
                        # Validate parameters
                        validation = tester.validate_search_params(params, user_input)
                        if validation:
                            print(f"\n🔍 Parameter Validation:")
                            for param, is_valid in validation.items():
                                status = "✅" if is_valid else "❌"
                                print(f"   {status} {param}")
                    else:
                        print(f"\n⚠️  No search parameters found in response")
                    
                    print(f"\n📝 Full Response: {response}")
            
            except Exception as e:
                print(f"\n❌ Error processing query: {e}")
        
        except KeyboardInterrupt:
            print("\n\n👋 Demo interrupted by user. Goodbye!")
            break
        except EOFError:
            print("\n\n👋 Demo ended. Goodbye!")
            break


if __name__ == "__main__":
    main()