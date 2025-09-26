#!/bin/bash

# Comprehensive corruption testing script
# This script runs all combinations of train/test corruptions for systematic evaluation

# Configuration
EPOCHS=20
MODE="test"
MODEL="ds_faster"
CHECKPOINT_ROOT="/workspace/results/20_epoch_cpu32_all_models_clean_20250906-224258"
BASE_LOG_FOLDER="ext_5fps"

# Color codes for output formatting
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Corruption types to test
CORRUPTIONS=("none" "gaussian_noise" "motion_blur" "defocus_blur" "uneven_illumination" "smoke_effect" "random_corruptions")

# Function to print colored output
print_status() {
    local color=$1
    local message=$2
    echo -e "${color}${message}${NC}"
}

# Function to run a single test
run_test() {
    local train_corruption=$1
    local test_corruption=$2
    local test_number=$3
    local total_tests=$4
    
    print_status $BLUE "[$test_number/$total_tests] Testing: Train=$train_corruption, Test=$test_corruption"
    
    # Generate log subfolder name
    local log_subfolder="${BASE_LOG_FOLDER}_${train_corruption:0:1}${test_corruption:0:1}_${test_number}"
    
    # Build and execute command
    local cmd="./run_train_test.sh --epochs $EPOCHS --mode $MODE --model $MODEL --train-corruption $train_corruption --test-corruption $test_corruption --checkpoint-root $CHECKPOINT_ROOT --log-subfolder $log_subfolder"
    
    print_status $YELLOW "Command: $cmd"
    
    # Execute the command
    if $cmd; then
        print_status $GREEN "✅ SUCCESS: Train=$train_corruption, Test=$test_corruption"
    else
        print_status $RED "❌ FAILED: Train=$train_corruption, Test=$test_corruption"
        echo "Failed command: $cmd" >> failed_tests.log
    fi
    
    echo "----------------------------------------"
}

# Main execution
main() {
    print_status $GREEN "🚀 Starting comprehensive corruption testing..."
    print_status $BLUE "Configuration:"
    echo "  - Epochs: $EPOCHS"
    echo "  - Mode: $MODE"
    echo "  - Model: $MODEL"
    echo "  - Checkpoint Root: $CHECKPOINT_ROOT"
    echo "  - Base Log Folder: $BASE_LOG_FOLDER"
    echo ""
    
    # Calculate total number of tests
    local total_tests=$((${#CORRUPTIONS[@]} * ${#CORRUPTIONS[@]}))
    print_status $YELLOW "Total tests to run: $total_tests"
    echo ""
    
    # Clear previous failed tests log
    > failed_tests.log
    
    # Counter for test numbering
    local test_counter=1
    local start_time=$(date +%s)
    
    # Run all combinations
    for train_corruption in "${CORRUPTIONS[@]}"; do
        for test_corruption in "${CORRUPTIONS[@]}"; do
            run_test "$train_corruption" "$test_corruption" "$test_counter" "$total_tests"
            ((test_counter++))
            
            # Add a small delay between tests to avoid overwhelming the system
            sleep 2
        done
    done
    
    # Calculate and display total time
    local end_time=$(date +%s)
    local total_time=$((end_time - start_time))
    local hours=$((total_time / 3600))
    local minutes=$(((total_time % 3600) / 60))
    local seconds=$((total_time % 60))
    
    print_status $GREEN "🎉 All corruption tests completed!"
    print_status $BLUE "Total time: ${hours}h ${minutes}m ${seconds}s"
    
    # Check for failed tests
    if [[ -s failed_tests.log ]]; then
        print_status $RED "⚠️  Some tests failed. Check failed_tests.log for details."
    else
        print_status $GREEN "✅ All tests completed successfully!"
        rm -f failed_tests.log
    fi
    
    print_status $YELLOW "Results summary available in: $CHECKPOINT_ROOT"
}

# Priority testing function (most important combinations first)
run_priority_tests() {
    print_status $GREEN "🎯 Running priority corruption tests..."
    
    # Priority combinations (most commonly studied in literature)
    local priority_tests=(
        "none none"
        "none gaussian_noise"
        "none motion_blur"
        "none defocus_blur"
        "none uneven_illumination"
        "none smoke_effect"
        "gaussian_noise gaussian_noise"
        "motion_blur motion_blur"
        "defocus_blur defocus_blur"
        "uneven_illumination uneven_illumination"
        "smoke_effect smoke_effect"
    )
    
    local total_priority=${#priority_tests[@]}
    local test_counter=1
    
    for test_combo in "${priority_tests[@]}"; do
        read -r train_corruption test_corruption <<< "$test_combo"
        run_test "$train_corruption" "$test_corruption" "$test_counter" "$total_priority"
        ((test_counter++))
        sleep 2
    done
}

# Parse command line arguments
case "${1:-all}" in
    "all")
        main
        ;;
    "priority")
        run_priority_tests
        ;;
    "help"|"-h"|"--help")
        echo "Usage: $0 [all|priority|help]"
        echo "  all      - Run all corruption combinations (default)"
        echo "  priority - Run only priority corruption combinations"
        echo "  help     - Show this help message"
        ;;
    *)
        print_status $RED "Unknown option: $1"
        echo "Use '$0 help' for usage information"
        exit 1
        ;;
esac