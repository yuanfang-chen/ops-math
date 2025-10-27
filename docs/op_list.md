# 算子列表

> 说明：
> - **算子目录**：目录名为算子名小写下划线形式，每个目录承载该算子所有交付件，包括代码实现、examples、文档等，目录介绍参见[项目目录](context/dir_structure.md)。
> - **算子执行硬件单元**：大部分算子运行在AI Core，少部分算子运行在AI CPU。默认情况下，项目中提到的算子一般指AI Core算子。关于AI Core和AI CPU详细介绍参见[《Ascend C算子开发》](https://hiascend.com/document/redirect/CannCommunityOpdevAscendC)中“概念原理和术语 > 硬件架构与数据处理原理”。
> - **算子接口列表**：为方便调用算子，CANN提供一套C API执行算子，一般以aclnn为前缀，全量接口参见[aclnn列表](op_api_list.md)。

项目提供的所有算子分类和算子列表如下：

<table><thead>
  <tr>
    <th rowspan="2">算子分类</th>
    <th rowspan="2">算子目录</th>
    <th colspan="2">算子实现</th>
    <th>aclnn调用</th>
    <th>图模式调用</th>
    <th rowspan="2">算子执行硬件单元</th>
    <th rowspan="2">说明</th>
  </tr>
  <tr>
    <th>op_kernel</th>
    <th>op_host</th>
    <th>op_api</th>
    <th>op_graph</th>
  </tr></thead>
<tbody>
  <tr>
    <td>math</td>
    <td><a href="../math/add_lora/README.md">add_lora</a></td>
    <td>待定</td>
    <td>待定</td>
    <td>待定</td>
    <td>待定</td>
    <td>AI Core</td>
    <td>将输入x根据输入索引indices，分别和对应的weightA，weightB相乘，然后将结果累加到输入y上并输出。</td>
  </tr>
  <tr>
    <td>math</td>
    <td><a href="../math/angle_v2/README.md">angle_v2</a></td>
    <td>待定</td>
    <td>待定</td>
    <td>待定</td>
    <td>待定</td>
    <td>AI Core</td>
    <td>为输入张量的每一个元素取角度（单位：弧度）。</td>
  </tr>
  <tr>
    <td>math</td>
    <td><a href="../math/diag_v2/README.md">diag_v2</a></td>
    <td>待定</td>
    <td>待定</td>
    <td>待定</td>
    <td>待定</td>
    <td>AI Core</td>
    <td>根据输入的二维张量，提取由diagonal指定的对角线元素。</td>
  </tr>
  <tr>
    <td>math</td>
    <td> </td>
    <td> </td>
    <td> </td>
    <td> </td>
    <td> </td>
    <td> </td>
    <td> </td>
  </tr>
    <tr>
    <td>math</td>
    <td> </td>
    <td> </td>
    <td> </td>
    <td> </td>
    <td> </td>
    <td> </td>
    <td> </td>
  </tr>
</tbody>
</table>