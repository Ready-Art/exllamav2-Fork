#ifndef _ext_gdn_h
#define _ext_gdn_h

#include <torch/extension.h>

void gdn_recurrent_scan
(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor g,
    torch::Tensor beta,
    torch::Tensor state,
    torch::Tensor out,
    torch::Tensor row_map
);

#endif
