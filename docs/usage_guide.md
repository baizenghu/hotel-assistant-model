# Usage Guide

This guide will help you get started with the Hotel Assistant Model and explore its capabilities.

## Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/hotel-assistant-model.git
cd hotel-assistant-model

# Run setup script
bash scripts/setup_environment.sh

# Activate environment
source venv/bin/activate
```

### 2. Basic Testing

```bash
# Test your model
python examples/run_tests.py --model-path /path/to/your/model

# Interactive demo
python examples/interactive_demo.py --model-path /path/to/your/model
```

## Understanding the Model

### Two Operating Modes

The hotel assistant model operates in two distinct modes:

#### 1. Direct Recommendation Mode

In this mode, the model directly recommends specific hotels based on user queries.

**Input Format:** `user: [query]\nassistant: `

**Example:**
```python
from hotel_assistant import HotelAssistantTester

tester = HotelAssistantTester("/path/to/model")
tester.load_model()

query = "我需要一家价格700-800元的酒店，评分4.5分以上"
response, hotels = tester.test_direct_recommendation(query)

print(f"Recommended hotels: {hotels}")
# Output: ['北京天伦王朝酒店', '北京康铭大厦精品酒店']
```

#### 2. Search Parameter Generation Mode

In this mode, the model generates structured search parameters from natural language queries.

**Input Format:** `user: [query]\nsearch: `

**Example:**
```python
query = "我需要一家价格700-800元的酒店，评分4.5分以上"
response, params = tester.test_search_generation(query)

print(f"Search parameters: {params}")
# Output: {"price_range_lower": 700, "price_range_upper": 800, "rating_range_lower": 4.5}
```

## Detailed Examples

### Example 1: Price Range Query

```python
# Query with price constraints
query = "帮我找一家200-300元的经济型酒店"

# Direct recommendation
response, hotels = tester.test_direct_recommendation(query)
print("Recommended hotels:", hotels)

# Search parameters
response, params = tester.test_search_generation(query)
print("Search parameters:", params)
# Expected: {"price_range_lower": 200, "price_range_upper": 300, "type": "经济型"}
```

### Example 2: Facility Requirements

```python
# Query with facility requirements
query = "找一家有游泳池和健身房的高档型酒店"

response, hotels = tester.test_direct_recommendation(query)
print("Hotels with facilities:", hotels)

response, params = tester.test_search_generation(query)
print("Extracted facilities:", params.get("facilities", []))
# Expected: {"facilities": ["游泳池", "健身房"], "type": "高档型"}
```

### Example 3: Rating Requirements

```python
# Query with rating constraints
query = "推荐一家评分4.5分以上的酒店，要有早餐服务"

response, params = tester.test_search_generation(query)
print("Rating requirement:", params.get("rating_range_lower"))
print("Facilities:", params.get("facilities"))
# Expected: {"rating_range_lower": 4.5, "facilities": ["早餐服务"]}
```

## Advanced Usage

### Custom Configuration

```python
from hotel_assistant.utils import ModelConfig, load_model_safe

# Custom model configuration
config = ModelConfig(
    model_path="/path/to/model",
    temperature=0.3,      # Lower temperature for more deterministic outputs
    max_new_tokens=100,   # Shorter responses
    top_p=0.95           # Adjust sampling
)

# Load with custom config
model, tokenizer = load_model_safe(config)
```

### Batch Processing

```python
# Process multiple queries efficiently
queries = [
    "找一家700-800元的酒店",
    "推荐高档型酒店，有游泳池",
    "要一家靠近地铁站的经济型酒店"
]

results = []
for query in queries:
    response, hotels = tester.test_direct_recommendation(query)
    results.append({
        "query": query,
        "hotels": hotels,
        "response": response
    })

# Analyze results
for result in results:
    print(f"Query: {result['query']}")
    print(f"Hotels found: {len(result['hotels'])}")
    print("---")
```

### Parameter Validation

```python
# Validate extracted parameters
query = "找一家500-600元的酒店，评分4分以上"
response, params = tester.test_search_generation(query)

if params:
    validation = tester.validate_search_params(params, query)
    print("Validation results:")
    for param_type, is_valid in validation.items():
        status = "✅" if is_valid else "❌"
        print(f"{status} {param_type}")
```

## Performance Optimization

### GPU Memory Management

```python
import torch

# Clear GPU cache before loading large models
torch.cuda.empty_cache()

# Monitor GPU memory usage
if torch.cuda.is_available():
    print(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    print(f"GPU memory reserved: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
```

### Model Loading Optimization

```python
# Load model once and reuse
class HotelAssistantService:
    def __init__(self, model_path):
        self.tester = HotelAssistantTester(model_path)
        self.tester.load_model()  # Load once
    
    def get_recommendations(self, query):
        return self.tester.test_direct_recommendation(query)
    
    def get_search_params(self, query):
        return self.tester.test_search_generation(query)

# Use service for multiple queries
service = HotelAssistantService("/path/to/model")

# Multiple calls without reloading
hotels1 = service.get_recommendations("query1")
hotels2 = service.get_recommendations("query2")
```

## Error Handling

### Common Issues and Solutions

#### 1. Model Loading Errors

```python
try:
    tester = HotelAssistantTester("/path/to/model")
    tester.load_model()
except ValueError as e:
    print(f"Model loading failed: {e}")
    # Check if model path exists and contains required files
    
except RuntimeError as e:
    print(f"Runtime error (possibly CUDA/memory): {e}")
    # Try reducing batch size or using CPU
```

#### 2. Memory Issues

```python
import torch

# Check available memory before loading
if torch.cuda.is_available():
    free_memory = torch.cuda.get_device_properties(0).total_memory
    print(f"Available GPU memory: {free_memory / 1024**3:.2f} GB")
    
    if free_memory < 8 * 1024**3:  # Less than 8GB
        print("Warning: Limited GPU memory. Consider using CPU or smaller batch size.")
```

#### 3. Generation Issues

```python
# Handle generation failures gracefully
def safe_generate_recommendation(tester, query, max_retries=3):
    for attempt in range(max_retries):
        try:
            response, hotels = tester.test_direct_recommendation(query)
            return response, hotels
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            if attempt == max_retries - 1:
                return "Generation failed", []
    
    return "Max retries exceeded", []
```

## Best Practices

### 1. Query Formatting

- Use clear, specific language
- Include all relevant criteria (price, location, facilities)
- Use consistent terminology

**Good examples:**
```
"找一家价格700-800元的酒店，评分4.5分以上"
"推荐一家高档型酒店，要有游泳池和健身房"
"需要一家靠近地铁站的经济型酒店，有免费WiFi"
```

**Avoid:**
```
"随便推荐个酒店"  # Too vague
"找个便宜的住的地方"  # Unclear criteria
```

### 2. Result Interpretation

- Always check if hotels list is not empty before using
- Validate search parameters before using in actual search
- Consider using both modes for comprehensive results

### 3. Performance Considerations

- Load model once and reuse for multiple queries
- Use appropriate temperature settings (0.3-0.7)
- Monitor GPU memory usage for large batch processing

## Integration Examples

### Web API Integration

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI()

# Initialize service once
hotel_service = HotelAssistantService("/path/to/model")

class QueryRequest(BaseModel):
    query: str
    mode: str = "recommendation"  # or "search"

@app.post("/hotel-query")
async def process_query(request: QueryRequest):
    try:
        if request.mode == "recommendation":
            response, hotels = hotel_service.get_recommendations(request.query)
            return {"response": response, "hotels": hotels}
        else:
            response, params = hotel_service.get_search_params(request.query)
            return {"response": response, "parameters": params}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

### CLI Tool Integration

```python
import click

@click.command()
@click.option('--model-path', required=True, help='Path to the model')
@click.option('--query', required=True, help='Hotel search query')
@click.option('--mode', default='recommendation', help='Mode: recommendation or search')
def hotel_cli(model_path, query, mode):
    """Hotel Assistant CLI Tool"""
    tester = HotelAssistantTester(model_path)
    tester.load_model()
    
    if mode == "recommendation":
        response, hotels = tester.test_direct_recommendation(query)
        click.echo(f"Hotels: {', '.join(hotels)}")
    else:
        response, params = tester.test_search_generation(query)
        click.echo(f"Parameters: {params}")

if __name__ == '__main__':
    hotel_cli()
```

## Troubleshooting

### Model Not Loading

1. Check model path exists
2. Verify all required files are present
3. Check file permissions
4. Ensure sufficient disk space and memory

### Poor Results

1. Verify model was properly fine-tuned
2. Check query format and language
3. Try adjusting generation parameters
4. Validate input data quality

### Performance Issues

1. Monitor GPU memory usage
2. Use appropriate batch sizes
3. Consider model quantization for memory constraints
4. Optimize tokenization and generation parameters

For more help, see the [API Reference](api_reference.md) or open an issue on GitHub.