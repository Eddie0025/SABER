#!/bin/bash

# Array of all domains
DOMAINS=("cybersecurity" "python" "javascript" "sql" "finance" "medical" "science" "architecture_qa" "architecture_planner" "humanities" "engineering" "cross_domain")

LOGFILE="scratch/phd_results.log"
echo "Starting PhD++ Gauntlet Run..." > $LOGFILE

for domain in "${DOMAINS[@]}"; do
    echo "Running $domain..."
    PYTHONPATH=. python3 scripts/test_specialist_gauntlet.py $domain >> $LOGFILE 2>&1
    echo "Finished $domain."
done

echo "All PhD++ tests completed successfully."
