import subprocess
import sys
import time

domains = ["cybersecurity", "medical", "finance", "cross_domain"]

def run_gauntlet():
    print("============================================================")
    print("🔥 RUNNING EXTENSIVE GAUNTLET SUITE")
    print("============================================================\n")
    
    for domain in domains:
        print(f"\n\n>>> STARTING GAUNTLET: {domain.upper()} <<<")
        print("------------------------------------------------------------")
        
        # Run the gauntlet for the domain
        cmd = ["python3", "scripts/test_specialist_gauntlet.py", domain]
        try:
            # We stream the output directly to stdout so it can be captured by the task logs
            process = subprocess.run(
                cmd, 
                env={"PYTHONPATH": "."},
                check=True
            )
        except subprocess.CalledProcessError as e:
            print(f"\n[ERROR] Gauntlet for {domain} failed with exit code {e.returncode}")
            sys.exit(1)
            
        print(f"\n>>> COMPLETED GAUNTLET: {domain.upper()} <<<")
        print("------------------------------------------------------------")
        time.sleep(2)  # brief pause before loading the next domain
        
if __name__ == "__main__":
    run_gauntlet()
