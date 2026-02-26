TEST_F(AsStridedInfershape, as_strided_infershape_test6_size_int64_other)
{
    std::vector<int64_t> inputSizeValues = {2, 4, 6};
    gert::InfershapeContextPara infershapeContextPara(
        "AsStrided",
        {{{{4, 8, 16}, {4, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, inputSizeValues.data()},
         {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, inputSizeValues.data()},
         {{{8}, {8}}, ge::DT_INT64, ge::FORMAT_ND, true, inputSizeValues.data()}},
        {
            {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 4, 8}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}