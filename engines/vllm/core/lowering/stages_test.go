package lowering

import (
	"reflect"
	"testing"
)

// The stage split is vLLM's own: these are get_pp_indices's outputs with VLLM_PP_LAYER_PARTITION
// unset, for layer counts with and without a remainder, printed from an earlier pin whose split
// the pin keeps (get_default_pp_partition, vllm/distributed/utils.py:211-265@3b3ffc97).
func TestPipelineStagesSplitLayersAsVLLMDoes(t *testing.T) {
	for _, c := range []struct {
		layers, pp int
		want       [][2]int
	}{
		{5, 2, [][2]int{{0, 3}, {3, 5}}},
		{5, 3, [][2]int{{0, 2}, {2, 4}, {4, 5}}},
		{5, 4, [][2]int{{0, 1}, {1, 2}, {2, 4}, {4, 5}}},
		{7, 2, [][2]int{{0, 4}, {4, 7}}},
		{7, 3, [][2]int{{0, 2}, {2, 5}, {5, 7}}},
		{7, 4, [][2]int{{0, 2}, {2, 4}, {4, 6}, {6, 7}}},
		{30, 2, [][2]int{{0, 15}, {15, 30}}},
		{30, 3, [][2]int{{0, 10}, {10, 20}, {20, 30}}},
		{30, 4, [][2]int{{0, 7}, {7, 15}, {15, 23}, {23, 30}}},
		{30, 8, [][2]int{{0, 3}, {3, 7}, {7, 11}, {11, 15}, {15, 19}, {19, 23}, {23, 27}, {27, 30}}},
		{61, 2, [][2]int{{0, 31}, {31, 61}}},
		{61, 3, [][2]int{{0, 20}, {20, 41}, {41, 61}}},
		{61, 4, [][2]int{{0, 15}, {15, 30}, {30, 46}, {46, 61}}},
		{61, 8, [][2]int{{0, 7}, {7, 14}, {14, 22}, {22, 30}, {30, 38}, {38, 46}, {46, 54}, {54, 61}}},
		{62, 2, [][2]int{{0, 31}, {31, 62}}},
		{62, 3, [][2]int{{0, 21}, {21, 42}, {42, 62}}},
		{62, 4, [][2]int{{0, 15}, {15, 31}, {31, 47}, {47, 62}}},
		{62, 8, [][2]int{{0, 7}, {7, 15}, {15, 23}, {23, 31}, {31, 39}, {39, 47}, {47, 55}, {55, 62}}},
		{78, 2, [][2]int{{0, 39}, {39, 78}}},
		{78, 3, [][2]int{{0, 26}, {26, 52}, {52, 78}}},
		{78, 4, [][2]int{{0, 19}, {19, 39}, {39, 59}, {59, 78}}},
		{78, 8, [][2]int{{0, 9}, {9, 19}, {19, 29}, {29, 39}, {39, 49}, {49, 59}, {59, 69}, {69, 78}}},
		{94, 2, [][2]int{{0, 47}, {47, 94}}},
		{94, 3, [][2]int{{0, 31}, {31, 63}, {63, 94}}},
		{94, 4, [][2]int{{0, 23}, {23, 47}, {47, 71}, {71, 94}}},
		{94, 8, [][2]int{{0, 11}, {11, 23}, {23, 35}, {35, 47}, {47, 59}, {59, 71}, {71, 83}, {83, 94}}},
	} {
		got := make([][2]int, 0, c.pp)
		for _, st := range ppStages(c.layers, c.pp) {
			got = append(got, [2]int{st.Start, st.End})
		}
		if !reflect.DeepEqual(got, c.want) {
			t.Errorf("%d layers over pp %d: %v, vLLM gives %v", c.layers, c.pp, got, c.want)
		}
	}
}
