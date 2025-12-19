#ifndef __MIRROR_PAD_TILING_DATA_H__
#define __MIRROR_PAD_TILING_DATA_H__

struct MirrorPadTilingData {
    uint32_t wSize;
    uint32_t alignWSize;        
    uint32_t padLeft;  
    uint32_t padRight;
    uint32_t blockNum;
    uint32_t ncPerCore;
    uint32_t tailNC;
    uint32_t ubElementNum;
    uint64_t workspacePerCore;
};
#endif // __MIRROR_PAD_TILING_DATA_H__