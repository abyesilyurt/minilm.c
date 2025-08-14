// demo.c
#include "tensor.h"
#include <stdio.h>
#include "tbf.h"
#include <stdlib.h>
#include <string.h>

int main(void)
{
    TbfFile *tf = tbf_open("../bert_weights.tbf");
    if (!tf)
    {
        fprintf(stderr, "Failed to open TBF file\n");
        exit(1);
    }

    tensor_t *query = tbf_get_tensor(tf, "encoder.layer.0.attention.self.query.weight");

    printf("query\n");
    tensor_print(*query);

    // new view 1, 384, 12, 32
    tensor_t *query_view = tensor_view(3, (uint32_t[]){12, 384, 32}, (uint64_t[]){384 * 32, 32, 1}, query->data);
    printf("query_view\n");
    tensor_print(*query_view);
}
