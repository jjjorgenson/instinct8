"""
Load testing script for instinct8-sidecar compression service.

Simulates 1,000 concurrent sessions with 10,000 total compression requests
to validate performance targets and collect baseline metrics.
"""
import asyncio
import time
import json
from typing import List, Dict, Any
from dataclasses import dataclass, asdict
import aiohttp
import numpy as np
from datetime import datetime

@dataclass
class CompressionRequest:
    """Compression request payload."""
    context: List[Dict[str, str]]
    goal: str
    constraints: List[str]
    strategy: str = "selective-salience"
    keep_recent_turns: int = 3

@dataclass
class LoadTestResult:
    """Load test results."""
    total_requests: int
    successful_requests: int
    failed_requests: int
    latency_p50: float
    latency_p95: float
    latency_p99: float
    latency_max: float
    latency_mean: float
    compression_ratio_mean: float
    throughput_rps: float
    duration_seconds: float
    timestamp: str

class LoadTester:
    """Load testing orchestrator."""
    
    def __init__(
        self,
        sidecar_url: str = "http://localhost:8765",
        num_sessions: int = 1000,
        num_requests: int = 10000,
        max_concurrency: int = 100
    ):
        self.sidecar_url = sidecar_url
        self.num_sessions = num_sessions
        self.num_requests = num_requests
        self.max_concurrency = max_concurrency
        self.results: List[Dict[str, Any]] = []
        
    def generate_test_context(self, session_id: int, request_id: int) -> CompressionRequest:
        """Generate realistic test context for compression."""
        # Vary context size to simulate real usage (50-200 turns)
        num_turns = np.random.randint(50, 200)
        
        context = []
        for i in range(num_turns):
            role = "user" if i % 2 == 0 else "assistant"
            # Generate realistic conversation content
            content = f"Session {session_id}, turn {i}: This is simulated conversation content for load testing. " * np.random.randint(5, 15)
            context.append({"role": role, "content": content})
        
        goal = f"Load test goal for session {session_id}"
        constraints = [
            f"Session {session_id} constraint 1",
            f"Session {session_id} constraint 2"
        ]
        
        return CompressionRequest(
            context=context,
            goal=goal,
            constraints=constraints
        )
    
    async def compress_request(
        self,
        session: aiohttp.ClientSession,
        session_id: int,
        request_id: int
    ) -> Dict[str, Any]:
        """Execute single compression request."""
        start_time = time.perf_counter()
        
        try:
            request = self.generate_test_context(session_id, request_id)
            payload = asdict(request)
            
            async with session.post(
                f"{self.sidecar_url}/compress",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=30)
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    latency = time.perf_counter() - start_time
                    
                    return {
                        "success": True,
                        "latency": latency,
                        "compression_ratio": data.get("compression_ratio", 0),
                        "session_id": session_id,
                        "request_id": request_id
                    }
                else:
                    return {
                        "success": False,
                        "error": f"HTTP {response.status}",
                        "latency": time.perf_counter() - start_time,
                        "session_id": session_id,
                        "request_id": request_id
                    }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "latency": time.perf_counter() - start_time,
                "session_id": session_id,
                "request_id": request_id
            }
    
    async def run_load_test(self) -> LoadTestResult:
        """Execute full load test."""
        print(f"Starting load test: {self.num_sessions} sessions, {self.num_requests} requests")
        print(f"Concurrency: {self.max_concurrency}")
        
        start_time = time.perf_counter()
        
        # Calculate requests per session
        requests_per_session = self.num_requests // self.num_sessions
        
        # Create semaphore for concurrency control
        semaphore = asyncio.Semaphore(self.max_concurrency)
        
        async with aiohttp.ClientSession() as session:
            tasks = []
            request_id = 0
            
            for session_id in range(self.num_sessions):
                for req_in_session in range(requests_per_session):
                    async def limited_request(sid=session_id, rid=request_id):
                        async with semaphore:
                            return await self.compress_request(session, sid, rid)
                    
                    tasks.append(limited_request())
                    request_id += 1
            
            # Execute all requests
            results = await asyncio.gather(*tasks, return_exceptions=True)
        
        end_time = time.perf_counter()
        duration = end_time - start_time
        
        # Process results
        successful = [r for r in results if isinstance(r, dict) and r.get("success")]
        failed = [r for r in results if isinstance(r, dict) and not r.get("success")]
        
        latencies = [r["latency"] for r in successful]
        compression_ratios = [r.get("compression_ratio", 0) for r in successful if r.get("compression_ratio")]
        
        # Calculate statistics
        result = LoadTestResult(
            total_requests=len(results),
            successful_requests=len(successful),
            failed_requests=len(failed),
            latency_p50=np.percentile(latencies, 50) if latencies else 0,
            latency_p95=np.percentile(latencies, 95) if latencies else 0,
            latency_p99=np.percentile(latencies, 99) if latencies else 0,
            latency_max=max(latencies) if latencies else 0,
            latency_mean=np.mean(latencies) if latencies else 0,
            compression_ratio_mean=np.mean(compression_ratios) if compression_ratios else 0,
            throughput_rps=len(successful) / duration if duration > 0 else 0,
            duration_seconds=duration,
            timestamp=datetime.now().isoformat()
        )
        
        return result

def print_results(result: LoadTestResult):
    """Print load test results."""
    print("\n" + "="*80)
    print("LOAD TEST RESULTS")
    print("="*80)
    print(f"Timestamp: {result.timestamp}")
    print(f"\nExecution:")
    print(f"  Total requests: {result.total_requests:,}")
    print(f"  Successful: {result.successful_requests:,} ({result.successful_requests/result.total_requests*100:.1f}%)")
    print(f"  Failed: {result.failed_requests:,} ({result.failed_requests/result.total_requests*100:.1f}%)")
    print(f"  Duration: {result.duration_seconds:.2f}s")
    print(f"  Throughput: {result.throughput_rps:.2f} req/s")
    print(f"\nLatency (seconds):")
    print(f"  P50: {result.latency_p50:.3f}s")
    print(f"  P95: {result.latency_p95:.3f}s")
    print(f"  P99: {result.latency_p99:.3f}s")
    print(f"  Max: {result.latency_max:.3f}s")
    print(f"  Mean: {result.latency_mean:.3f}s")
    print(f"\nCompression:")
    print(f"  Mean ratio: {result.compression_ratio_mean:.3f}")
    print("\nTarget Validation:")
    print(f"  ✅ P95 < 15s: {'PASS' if result.latency_p95 < 15 else 'FAIL'} ({result.latency_p95:.3f}s)")
    print(f"  ✅ Success rate > 95%: {'PASS' if result.successful_requests/result.total_requests > 0.95 else 'FAIL'} ({result.successful_requests/result.total_requests*100:.1f}%)")
    print("="*80)

async def main():
    """Main load test execution."""
    tester = LoadTester(
        sidecar_url="http://localhost:8765",
        num_sessions=1000,
        num_requests=10000,
        max_concurrency=100
    )
    
    result = await tester.run_load_test()
    print_results(result)
    
    # Save results to file
    with open("load-test-results.json", "w") as f:
        json.dump(asdict(result), f, indent=2)
    print(f"\nResults saved to load-test-results.json")

if __name__ == "__main__":
    asyncio.run(main())
