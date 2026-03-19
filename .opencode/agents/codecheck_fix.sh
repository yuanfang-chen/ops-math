#!/bin/bash
# Codecheck Fix Agent for Ascend Ops
# Usage: opencode agent run codecheck_fix --file=<file_path> --line=<line_number> --issue=<issue_type>

# Source CANN environment
source /root/Ascend/cann-9.0.0/set_env.sh

# Parse arguments
FILE=""
LINE=""
ISSUE=""

while [[ $# -gt 0 ]]; do
  case $1 in
    --file=*)
      FILE="${1#*=}"
      shift
      ;;
    --line=*)
      LINE="${1#*=}"
      shift
      ;;
    --issue=*)
      ISSUE="${1#*=}"
      shift
      ;;
    *)
      shift
      ;;
  esac
done

echo "=================================="
echo "Codecheck Fix Agent"
echo "=================================="
echo "File: $FILE"
echo "Line: $LINE"
echo "Issue: $ISSUE"
echo ""

# Step 1: Search similar files for reference patterns
echo "Step 1: Searching for similar patterns in the codebase..."
echo ""

# Get file extension
EXT="${FILE##*.}"
FILENAME=$(basename "$FILE")

# Search for similar files in the same directory structure
DIR=$(dirname "$FILE")
echo "Searching in: $DIR"
echo ""

# Find similar files with same extension
find . -name "*.$EXT" -type f | grep -v ".git" | head -20 | while read similar_file; do
  if [ "$similar_file" != "$FILE" ]; then
    echo "Found similar file: $similar_file"
  fi
done

echo ""
echo "Step 2: Building the project to verify the fix..."
echo ""

# Build the project
bash build.sh --pkg --soc=ascend950 --vendor_name=custom --ops=current_ops -j16

if [ $? -eq 0 ]; then
  echo ""
  echo "=================================="
  echo "Build successful!"
  echo "=================================="
else
  echo ""
  echo "=================================="
  echo "Build failed! Please check the errors above."
  echo "=================================="
fi
