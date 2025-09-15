#!/usr/bin/env python3
"""
Hotel Assistant Model Tester

A comprehensive testing framework for the hotel recommendation model.
Supports both direct recommendation mode and search parameter generation mode.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import json
import time
import re
from typing import List, Tuple, Dict, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HotelAssistantTester:
    """
    A comprehensive tester for the hotel assistant model.
    
    This class provides methods to test both direct hotel recommendation
    and search parameter generation capabilities of the fine-tuned model.
    """
    
    def __init__(self, model_path: str):
        """
        Initialize the tester with model path.
        
        Args:
            model_path (str): Path to the fine-tuned model directory
        """
        self.model_path = model_path
        self.model = None
        self.tokenizer = None
        
    def load_model(self) -> None:
        """Load the model and tokenizer."""
        logger.info("Loading hotel assistant model...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, 
            trust_remote_code=True
        )
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )
        
        logger.info(f"Model loaded successfully! Device: {self.model.device}")
        
    def test_direct_recommendation(
        self, 
        user_query: str, 
        max_new_tokens: int = 150
    ) -> Tuple[str, List[str]]:
        """
        Test direct hotel recommendation capability.
        
        Args:
            user_query (str): User's hotel search query
            max_new_tokens (int): Maximum tokens to generate
            
        Returns:
            Tuple[str, List[str]]: Model response and extracted hotel names
        """
        if not self.model or not self.tokenizer:
            raise ValueError("Model not loaded. Call load_model() first.")
            
        # Use format that triggers direct recommendation
        text = f'user: {user_query}\nassistant: '
        
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        
        start_time = time.time()
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.5,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        generation_time = time.time() - start_time
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = generated_text[len(text):].strip()
        
        # Extract hotel names
        hotel_names = self.extract_hotel_names(response)
        
        logger.info(f"Direct recommendation completed in {generation_time:.2f}s")
        if hotel_names:
            logger.info(f"Recommended hotels: {', '.join(hotel_names)}")
        
        return response, hotel_names
    
    def test_search_generation(
        self, 
        user_query: str, 
        max_new_tokens: int = 100
    ) -> Tuple[str, Optional[Dict]]:
        """
        Test search parameter generation capability.
        
        Args:
            user_query (str): User's hotel search query
            max_new_tokens (int): Maximum tokens to generate
            
        Returns:
            Tuple[str, Optional[Dict]]: Model response and extracted search parameters
        """
        if not self.model or not self.tokenizer:
            raise ValueError("Model not loaded. Call load_model() first.")
            
        # Use format that triggers search parameter generation
        text = f'user: {user_query}\nsearch: '
        
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        
        start_time = time.time()
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.3,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        generation_time = time.time() - start_time
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = generated_text[len(text):].strip()
        
        # Extract search parameters
        search_params = self.extract_search_params(response)
        
        logger.info(f"Search generation completed in {generation_time:.2f}s")
        if search_params:
            logger.info(f"Generated search parameters: {search_params}")
        
        return response, search_params
    
    def extract_hotel_names(self, text: str) -> List[str]:
        """
        Extract hotel names from generated text.
        
        Args:
            text (str): Generated text containing hotel recommendations
            
        Returns:
            List[str]: List of extracted hotel names
        """
        hotel_patterns = [
            r'北京[\w\(\)（）]+?酒店',
            r'北京[\w\(\)（）]+?饭店', 
            r'北京[\w\(\)（）]+?宾馆',
            r'如家[\w\(\)（）]*',
            r'锦江[\w\(\)（）]*',
            r'格林豪泰[\w\(\)（）]*',
            r'速8[\w\(\)（）]*',
            r'7天[\w\(\)（）]*'
        ]
        
        hotel_names = set()
        for pattern in hotel_patterns:
            matches = re.findall(pattern, text)
            hotel_names.update(matches)
        
        return list(hotel_names)
    
    def extract_search_params(self, response: str) -> Optional[Dict]:
        """
        Extract JSON search parameters from model response.
        
        Args:
            response (str): Model response containing search parameters
            
        Returns:
            Optional[Dict]: Extracted search parameters or None
        """
        json_pattern = r'\{[^}]*\}'
        matches = re.findall(json_pattern, response)
        
        for match in matches:
            try:
                params = json.loads(match)
                return params
            except json.JSONDecodeError:
                continue
        
        return None
    
    def validate_search_params(self, params: Dict, user_query: str) -> Dict[str, bool]:
        """
        Validate the extracted search parameters.
        
        Args:
            params (Dict): Search parameters to validate
            user_query (str): Original user query for context
            
        Returns:
            Dict[str, bool]: Validation results
        """
        validation = {}
        
        # Validate price range
        if "price_range_lower" in params and "price_range_upper" in params:
            lower = params["price_range_lower"]
            upper = params["price_range_upper"]
            validation["price_range"] = (
                isinstance(lower, (int, float)) and 
                isinstance(upper, (int, float)) and 
                lower <= upper
            )
        
        # Validate rating
        if "rating_range_lower" in params:
            rating = params["rating_range_lower"]
            validation["rating"] = (
                isinstance(rating, (int, float)) and 
                0 <= rating <= 5
            )
        
        # Validate hotel type
        if "type" in params:
            valid_types = ["经济型", "舒适型", "高档型", "豪华型"]
            validation["hotel_type"] = params["type"] in valid_types
        
        # Validate facilities
        if "facilities" in params:
            validation["facilities"] = (
                isinstance(params["facilities"], list) and 
                len(params["facilities"]) > 0
            )
        
        return validation
    
    def run_comprehensive_test(self) -> Dict[str, float]:
        """
        Run comprehensive tests on both modes.
        
        Returns:
            Dict[str, float]: Test results with success rates
        """
        test_cases = [
            "你好，你帮我找一家价格是700-800元的酒店呗，最好是4.5分以上的，我要安排我朋友住下。",
            "你好，我想带女朋友找一家最低价格在200-300元的经济型酒店住宿，给我推荐一家吧。",
            "太好了，吃过饭，我打算找一家可以提供接机服务和舒适型酒店住的，你能帮我推荐一家吗？",
            "我需要一家有游泳池、健身房的高档型酒店，价格不超过1000元。",
            "帮我找一家靠近地铁站的酒店，要有会议室和商务中心，评分4分以上。"
        ]
        
        logger.info("Starting comprehensive test suite...")
        
        # Test direct recommendation mode
        recommendation_success = 0
        for query in test_cases:
            _, hotel_names = self.test_direct_recommendation(query)
            if hotel_names:
                recommendation_success += 1
        
        # Test search parameter generation mode
        search_success = 0
        for query in test_cases:
            _, search_params = self.test_search_generation(query)
            if search_params:
                search_success += 1
        
        total_count = len(test_cases)
        results = {
            "direct_recommendation_rate": recommendation_success / total_count,
            "search_generation_rate": search_success / total_count,
            "total_tests": total_count
        }
        
        logger.info(f"Test completed. Results: {results}")
        return results