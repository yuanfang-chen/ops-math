# AscendC算子
export LD_LIBRARY_PATH=/home/user/Ascend/ascend-toolkit/latest/opp/vendors/customize/op_api/lib:$LD_LIBRARY_PATH

# ACLNN算子
# export LD_LIBRARY_PATH=$LD_LIBRARY_PATH

python3 /mnt/workspace/gitCode/l_soda/ascendoptest-master/run_test.py -i reduce_mean_with_count.json -c cases.json