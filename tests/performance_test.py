#!/usr/bin/env python
# ============================================================
# Legal Judgment Prediction System - Performance Test
# Purpose: Test API response speeds for all endpoints
# ============================================================

import time
import json
import httpx
import statistics
from pathlib import Path
from typing import List, Dict
from datetime import datetime

API_BASE = "http://localhost:8000"

# Test case: A sample legal case
TEST_CASE = """
The defendant was charged with breach of contract for failing to deliver goods on schedule. 
The contract explicitly stated delivery by March 15, 2024. The defendant failed to meet this deadline, 
causing significant financial losses to the plaintiff. Email correspondence shows the defendant was aware 
of the deadline. The defendant claims force majeure but could not substantiate the claim with evidence. 
The plaintiff provided invoices showing $85,000 in documented damages. The breach caused cascade delays 
in the plaintiff's supply chain, requiring emergency procurement at premium rates. The defendant had 
received advance payment and failed to refund it despite non-delivery after 60 days.
"""

class PerformanceTester:
    def __init__(self, api_base: str):
        self.api_base = api_base
        self.results = {}
        
    def wait_for_api(self, timeout: int = 30) -> bool:
        """Wait for API to be available."""
        print("⏳ Waiting for API to be available...")
        start = time.time()
        
        while time.time() - start < timeout:
            try:
                response = httpx.get(f"{self.api_base}/health", timeout=2)
                if response.status_code == 200:
                    print("✅ API is ready!\n")
                    return True
            except Exception:
                pass
            time.sleep(1)
        
        print("❌ API not responding")
        return False
    
    def test_endpoint(self, endpoint: str, method: str = "POST", 
                     payload: dict = None, runs: int = 3) -> Dict:
        """Test an endpoint multiple times and collect metrics."""
        print(f"🧪 Testing {method} {endpoint}")
        times = []
        
        for i in range(runs):
            try:
                start = time.time()
                
                if method == "POST":
                    response = httpx.post(
                        f"{self.api_base}{endpoint}",
                        json=payload,
                        timeout=60
                    )
                else:
                    response = httpx.get(
                        f"{self.api_base}{endpoint}",
                        timeout=60
                    )
                
                elapsed = time.time() - start
                
                if response.status_code == 200:
                    times.append(elapsed)
                    print(f"  Run {i+1}: {elapsed:.2f}s ✓")
                else:
                    print(f"  Run {i+1}: ERROR {response.status_code}")
                    
            except Exception as e:
                print(f"  Run {i+1}: Exception - {str(e)}")
        
        # Calculate statistics
        if times:
            result = {
                "endpoint": endpoint,
                "method": method,
                "runs": len(times),
                "min": min(times),
                "max": max(times),
                "mean": statistics.mean(times),
                "median": statistics.median(times),
                "total": sum(times),
            }
            if len(times) > 1:
                result["stdev"] = statistics.stdev(times)
            print(f"  Average: {result['mean']:.2f}s\n")
            return result
        else:
            return {"endpoint": endpoint, "error": "No successful runs"}
    
    def run_all_tests(self) -> None:
        """Run all performance tests."""
        if not self.wait_for_api():
            return
        
        print("=" * 60)
        print(" Performance Test Suite")
        print("=" * 60 + "\n")
        
        # Test 1: Health Check
        self.results["health"] = self.test_endpoint(
            "/health", 
            method="GET",
            runs=5
        )
        
        # Test 2: Predict (Full Pipeline)
        print("Testing full prediction pipeline (embedding + predict + retrieve + reasoning)...\n")
        self.results["predict"] = self.test_endpoint(
            "/predict",
            payload={"case_text": TEST_CASE},
            runs=3
        )
        
        # Test 3: Similar Cases Only
        print("Testing similarity search only...\n")
        self.results["similar"] = self.test_endpoint(
            "/similar_cases",
            payload={"case_text": TEST_CASE, "top_k": 5},
            runs=3
        )
        
        # Test 4: Reasoning Only
        print("Testing reasoning generation only...\n")
        self.results["reasoning"] = self.test_endpoint(
            "/reasoning",
            payload={
                "case_text": TEST_CASE,
                "prediction": "guilty",
                "confidence": 0.85
            },
            runs=2
        )
        
        # Test 5: Metrics
        print("Testing metrics endpoint...\n")
        self.results["metrics"] = self.test_endpoint(
            "/metrics",
            method="GET",
            runs=1
        )
        
        # Generate Report
        self.print_report()
    
    def print_report(self) -> None:
        """Print performance report."""
        print("\n" + "=" * 60)
        print(" 📊 Performance Report")
        print("=" * 60 + "\n")
        
        print(f"{'Endpoint':<20} {'Avg Time':<12} {'Min':<10} {'Max':<10} {'Runs':<6}")
        print("-" * 60)
        
        for name, result in self.results.items():
            if "error" in result:
                print(f"{name:<20} {'ERROR':<12}")
            else:
                print(f"{result['endpoint']:<20} {result.get('mean', 0):.3f}s {result.get('min', 0):.3f}s {result.get('max', 0):.3f}s {result.get('runs', 0):<6}")
        
        print("\n" + "=" * 60)
        print(" Detailed Results ")
        print("=" * 60 + "\n")
        
        for name, result in self.results.items():
            if "error" not in result:
                print(f"🔹 {result['endpoint']}")
                print(f"   Runs:       {result.get('runs', 0)}")
                print(f"   Min:        {result.get('min', 0):.3f}s")
                print(f"   Max:        {result.get('max', 0):.3f}s")
                print(f"   Mean:       {result.get('mean', 0):.3f}s")
                print(f"   Median:     {result.get('median', 0):.3f}s")
                if "stdev" in result:
                    print(f"   Std Dev:    {result.get('stdev', 0):.3f}s")
                print()
        
        # Recommendations
        print("=" * 60)
        print(" ⚡ Performance Recommendations")
        print("=" * 60 + "\n")
        
        predict_time = self.results.get("predict", {}).get("mean", 0)
        similar_time = self.results.get("similar", {}).get("mean", 0)
        reasoning_time = self.results.get("reasoning", {}).get("mean", 0)
        
        print(f"✓ Health Check: Fast ({self.results.get('health', {}).get('mean', 0):.3f}s)")
        
        if predict_time > 0:
            if predict_time < 1:
                print(f"✓ Predictions: Excellent ({predict_time:.3f}s)")
            elif predict_time < 3:
                print(f"⚠ Predictions: Good ({predict_time:.3f}s)")
            else:
                print(f"⚠ Predictions: Slow ({predict_time:.3f}s) - Consider GPU acceleration")
        
        if similar_time > 0:
            print(f"✓ Similarity Search: {similar_time:.3f}s")
        
        if reasoning_time > 0:
            print(f"✓ Reasoning: {reasoning_time:.3f}s")
        
        # Save results to JSON
        self.save_results()
    
    def save_results(self) -> None:
        """Save test results to JSON file."""
        output_file = Path(__file__).parent / "performance_results.json"
        
        results_data = {
            "timestamp": datetime.now().isoformat(),
            "api_base": self.api_base,
            "test_case_length": len(TEST_CASE),
            "results": {}
        }
        
        for name, result in self.results.items():
            if "error" not in result:
                results_data["results"][name] = {
                    "endpoint": result.get("endpoint"),
                    "method": result.get("method"),
                    "runs": result.get("runs"),
                    "min_ms": round(result.get("min", 0) * 1000, 2),
                    "max_ms": round(result.get("max", 0) * 1000, 2),
                    "mean_ms": round(result.get("mean", 0) * 1000, 2),
                    "median_ms": round(result.get("median", 0) * 1000, 2),
                }
        
        with open(output_file, "w") as f:
            json.dump(results_data, f, indent=2)
        
        print(f"💾 Results saved to: {output_file}\n")

if __name__ == "__main__":
    tester = PerformanceTester(API_BASE)
    tester.run_all_tests()
