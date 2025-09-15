#!/usr/bin/env python3
"""
Comprehensive tests for the hotel assistant model.
"""

import unittest
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from hotel_assistant import HotelAssistantTester
from hotel_assistant.utils import ModelConfig, check_gpu_availability


class TestHotelAssistant(unittest.TestCase):
    """Test cases for hotel assistant model."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test fixtures before all tests."""
        # You need to set this environment variable or pass as argument
        cls.model_path = os.environ.get('HOTEL_MODEL_PATH', '/path/to/your/model')
        
        if not os.path.exists(cls.model_path):
            raise unittest.SkipTest(f"Model not found at {cls.model_path}")
        
        cls.tester = HotelAssistantTester(cls.model_path)
        cls.tester.load_model()
        
        cls.test_queries = [
            "你好，你帮我找一家价格是700-800元的酒店呗，最好是4.5分以上的",
            "我想带女朋友找一家最低价格在200-300元的经济型酒店住宿",
            "找一家可以提供接机服务和舒适型酒店住的",
            "我需要一家有游泳池、健身房的高档型酒店",
            "帮我找一家靠近地铁站的酒店，要有会议室"
        ]
    
    def test_direct_recommendation(self):
        """Test direct hotel recommendation functionality."""
        success_count = 0
        
        for query in self.test_queries:
            with self.subTest(query=query):
                response, hotels = self.tester.test_direct_recommendation(query)
                
                # Check that we get a response
                self.assertIsNotNone(response)
                self.assertIsInstance(response, str)
                self.assertGreater(len(response), 0)
                
                # Check hotel extraction
                self.assertIsInstance(hotels, list)
                
                if hotels:
                    success_count += 1
                    # Verify hotel names are strings
                    for hotel in hotels:
                        self.assertIsInstance(hotel, str)
                        self.assertGreater(len(hotel), 0)
        
        # Expect at least 80% success rate
        success_rate = success_count / len(self.test_queries)
        self.assertGreaterEqual(success_rate, 0.8, 
                               f"Success rate {success_rate:.2f} below 80%")
    
    def test_search_parameter_generation(self):
        """Test search parameter generation functionality."""
        success_count = 0
        
        for query in self.test_queries:
            with self.subTest(query=query):
                response, params = self.tester.test_search_generation(query)
                
                # Check that we get a response
                self.assertIsNotNone(response)
                self.assertIsInstance(response, str)
                self.assertGreater(len(response), 0)
                
                # Check parameter extraction
                if params:
                    success_count += 1
                    self.assertIsInstance(params, dict)
                    self.assertGreater(len(params), 0)
                    
                    # Validate parameter types
                    for key, value in params.items():
                        self.assertIsInstance(key, str)
                        # Value can be various types (int, float, str, list)
                        self.assertIsNotNone(value)
        
        # Expect at least 80% success rate
        success_rate = success_count / len(self.test_queries)
        self.assertGreaterEqual(success_rate, 0.8,
                               f"Success rate {success_rate:.2f} below 80%")
    
    def test_hotel_name_extraction(self):
        """Test hotel name extraction functionality."""
        test_texts = [
            "推荐您去北京天伦王朝酒店住宿",
            "您可以选择锦江之星(北京王府井店)或7天连锁酒店",
            "没有提到具体酒店的文本",
            "格林豪泰和如家快捷酒店都不错"
        ]
        
        expected_counts = [1, 2, 0, 2]
        
        for text, expected_count in zip(test_texts, expected_counts):
            with self.subTest(text=text):
                hotels = self.tester.extract_hotel_names(text)
                self.assertIsInstance(hotels, list)
                self.assertEqual(len(hotels), expected_count)
    
    def test_search_parameter_extraction(self):
        """Test search parameter extraction functionality."""
        test_responses = [
            '{"price_range_lower": 700, "price_range_upper": 800}',
            'Some text {"rating_range_lower": 4.5} more text',
            'No JSON here at all',
            '{"type": "经济型", "facilities": ["WiFi", "早餐"]}'
        ]
        
        for i, response in enumerate(test_responses):
            with self.subTest(response=response):
                params = self.tester.extract_search_params(response)
                
                if i < 2 or i == 3:  # Responses with valid JSON
                    self.assertIsNotNone(params)
                    self.assertIsInstance(params, dict)
                else:  # Response without JSON
                    self.assertIsNone(params)
    
    def test_parameter_validation(self):
        """Test search parameter validation functionality."""
        test_cases = [
            # Valid parameters
            ({
                "price_range_lower": 700,
                "price_range_upper": 800,
                "rating_range_lower": 4.5,
                "type": "经济型",
                "facilities": ["WiFi", "早餐"]
            }, True),
            
            # Invalid price range (lower > upper)
            ({
                "price_range_lower": 800,
                "price_range_upper": 700
            }, False),
            
            # Invalid rating (> 5)
            ({
                "rating_range_lower": 6.0
            }, False),
            
            # Invalid hotel type
            ({
                "type": "InvalidType"
            }, False),
            
            # Invalid facilities (not a list)
            ({
                "facilities": "WiFi"
            }, False)
        ]
        
        for params, should_be_valid in test_cases:
            with self.subTest(params=params):
                validation = self.tester.validate_search_params(params, "test query")
                self.assertIsInstance(validation, dict)
                
                if should_be_valid and len(validation) > 0:
                    # At least some validations should pass
                    self.assertTrue(any(validation.values()))
                elif not should_be_valid and len(validation) > 0:
                    # At least some validations should fail
                    self.assertTrue(any(not v for v in validation.values()))
    
    def test_comprehensive_test_suite(self):
        """Test the comprehensive test suite functionality."""
        results = self.tester.run_comprehensive_test()
        
        # Check result structure
        self.assertIsInstance(results, dict)
        self.assertIn("direct_recommendation_rate", results)
        self.assertIn("search_generation_rate", results)
        self.assertIn("total_tests", results)
        
        # Check data types
        self.assertIsInstance(results["direct_recommendation_rate"], float)
        self.assertIsInstance(results["search_generation_rate"], float)
        self.assertIsInstance(results["total_tests"], int)
        
        # Check reasonable values
        self.assertGreaterEqual(results["direct_recommendation_rate"], 0.0)
        self.assertLessEqual(results["direct_recommendation_rate"], 1.0)
        self.assertGreaterEqual(results["search_generation_rate"], 0.0)
        self.assertLessEqual(results["search_generation_rate"], 1.0)
        self.assertGreater(results["total_tests"], 0)


class TestUtilities(unittest.TestCase):
    """Test utility functions."""
    
    def test_gpu_availability_check(self):
        """Test GPU availability checking."""
        gpu_info = check_gpu_availability()
        
        self.assertIsInstance(gpu_info, dict)
        self.assertIn("cuda_available", gpu_info)
        self.assertIn("gpu_count", gpu_info)
        self.assertIn("gpu_names", gpu_info)
        
        self.assertIsInstance(gpu_info["cuda_available"], bool)
        self.assertIsInstance(gpu_info["gpu_count"], int)
        self.assertIsInstance(gpu_info["gpu_names"], list)


if __name__ == "__main__":
    # Run tests
    unittest.main(verbosity=2)