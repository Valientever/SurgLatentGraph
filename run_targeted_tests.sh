#!/bin/bash

# Targeted corruption testing script with specific patterns
# This script provides different testing strategies

# Configuration
EPOCHS=20
MODE="test"
MODEL="ds_faster"
CHECKPOINT_ROOT="/workspace/results/20_epoch_cpu32_all_models_clean_20250906-224258"
BASE_LOG_FOLDER="ext_5fps"

# Color codes
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

print_status() {
    local color=$1
    local message=$2
    echo -e "${color}${message}${NC}"
}

run_test() {
    local train_corruption=$1
    local test_corruption=$2
    local suffix=$3
    
    local log_subfolder="${BASE_LOG_FOLDER}_${suffix}"
    
    local cmd="./run_train_test.sh --epochs $EPOCHS --mode $MODE --model $MODEL --train-corruption $train_corruption --test-corruption $test_corruption --checkpoint-root $CHECKPOINT_ROOT --log-subfolder $log_subfolder"
    
    print_status $YELLOW "Running: Train=$train_corruption, Test=$test_corruption"
    print_status $BLUE "Log: $log_subfolder"
    
    if $cmd; then
        print_status $GREEN "✅ SUCCESS"
    else
        print_status $RED "❌ FAILED"
        return 1
    fi
    echo "----------------------------------------"
}

# Test Pattern 1: Clean model on all corruptions
test_clean_on_corruptions() {
    print_status $GREEN "🧪 Pattern 1: Clean model tested on all corruptions"
    
    local corruptions=("gaussian_noise" "motion_blur" "defocus_blur" "uneven_illumination" "smoke_effect" "random_corruptions")
    
    for i, corruption in "${corruptions[@]}"; do
        run_test "none" "$corruption" "clean_${corruption:0:2}_$((i+1))"
        sleep 2
    done
}

# Test Pattern 2: Same corruption for train and test
test_matched_corruptions() {
    print_status $GREEN "🧪 Pattern 2: Matched train/test corruptions (adaptation)"
    
    local corruptions=("gaussian_noise" "motion_blur" "defocus_blur" "uneven_illumination" "smoke_effect")
    
    for i, corruption in "${corruptions[@]}"; do
        run_test "$corruption" "$corruption" "adapt_${corruption:0:2}_$((i+1))"
        sleep 2
    done
}

# Test Pattern 3: Cross-corruption (train on one, test on another)
test_cross_corruptions() {
    print_status $GREEN "🧪 Pattern 3: Cross-corruption generalization"
    
    # Interesting cross-combinations
    local cross_tests=(
        "gaussian_noise motion_blur"
        "gaussian_noise defocus_blur"
        "motion_blur defocus_blur"
        "defocus_blur motion_blur"
        "uneven_illumination smoke_effect"
        "smoke_effect uneven_illumination"
    )
    
    for i, test_combo in "${cross_tests[@]}"; do
        read -r train_corruption test_corruption <<< "$test_combo"
        run_test "$train_corruption" "$test_corruption" "cross_${train_corruption:0:1}${test_corruption:0:1}_$((i+1))"
        sleep 2
    done
}

# Test Pattern 4: Baseline tests (essential comparisons)
test_baselines() {
    print_status $GREEN "🧪 Pattern 4: Baseline tests"
    
    # Essential baseline combinations
    run_test "none" "none" "baseline_clean"
    sleep 2
    run_test "none" "gaussian_noise" "baseline_gn"
    sleep 2
    run_test "gaussian_noise" "gaussian_noise" "baseline_gn_adapt"
    sleep 2
    run_test "none" "random_corruptions" "baseline_random"
}

# Test Pattern 5: Robustness evaluation
test_robustness() {
    print_status $GREEN "🧪 Pattern 5: Robustness evaluation"
    
    # Test most challenging corruptions
    local tough_corruptions=("gaussian_noise" "motion_blur" "smoke_effect")
    
    for i, corruption in "${tough_corruptions[@]}"; do
        run_test "none" "$corruption" "robust_${corruption:0:2}_$((i+1))"
        sleep 2
    done
}

# Main menu
show_menu() {
    print_status $BLUE "🎯 Targeted Corruption Testing Menu"
    echo ""
    echo "Choose a testing pattern:"
    echo "1) Clean on Corruptions    - Clean model vs all corruptions"
    echo "2) Matched Corruptions     - Train/test with same corruption"
    echo "3) Cross Corruptions       - Train on one, test on another"
    echo "4) Baselines              - Essential baseline tests"
    echo "5) Robustness             - Most challenging corruptions"
    echo "6) All Patterns           - Run all patterns above"
    echo "7) Custom                 - Enter custom train/test corruption"
    echo "q) Quit"
    echo ""
}

# Custom test function
run_custom_test() {
    read -p "Enter train corruption: " train_corruption
    read -p "Enter test corruption: " test_corruption
    read -p "Enter suffix for log folder: " suffix
    
    run_test "$train_corruption" "$test_corruption" "custom_${suffix}"
}

# Main execution
main() {
    while true; do
        show_menu
        read -p "Enter your choice [1-7/q]: " choice
        
        case $choice in
            1) test_clean_on_corruptions ;;
            2) test_matched_corruptions ;;
            3) test_cross_corruptions ;;
            4) test_baselines ;;
            5) test_robustness ;;
            6) 
                test_baselines
                test_clean_on_corruptions
                test_matched_corruptions
                test_cross_corruptions
                test_robustness
                ;;
            7) run_custom_test ;;
            q|Q) 
                print_status $GREEN "👋 Goodbye!"
                exit 0
                ;;
            *) 
                print_status $RED "Invalid choice. Please try again."
                ;;
        esac
        
        echo ""
        read -p "Press Enter to continue..."
        clear
    done
}

# Check if running with arguments
if [ $# -eq 0 ]; then
    main
else
    case "$1" in
        "clean") test_clean_on_corruptions ;;
        "matched") test_matched_corruptions ;;
        "cross") test_cross_corruptions ;;
        "baseline") test_baselines ;;
        "robust") test_robustness ;;
        "all") 
            test_baselines
            test_clean_on_corruptions
            test_matched_corruptions
            test_cross_corruptions
            test_robustness
            ;;
        *) 
            echo "Usage: $0 [clean|matched|cross|baseline|robust|all]"
            echo "Or run without arguments for interactive menu"
            ;;
    esac
fi