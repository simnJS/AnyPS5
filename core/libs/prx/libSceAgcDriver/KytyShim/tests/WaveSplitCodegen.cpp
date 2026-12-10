#include "Wave64Programs.hpp"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvWaveSplit.h"

#include <spirv-tools/libspirv.hpp>
#include <spirv/unified1/spirv.hpp>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using namespace Libs::Graphics;
using namespace Wave64Programs;
namespace Recompiler = Libs::Graphics::ShaderRecompiler;

constexpr const char* Name           = "kyty_shim_wave_split_codegen";
constexpr uint32_t    UserDataDwords = 8u;
constexpr uint32_t    WaveLanes      = 64u;

struct Program {
	const char*               name;
	std::span<const uint32_t> code;
	uint32_t                  threads;
	uint32_t                  lds_bytes;
	bool                      same_address_store;
};

const std::array Programs {
    Program {"lanes", LanesCode, 64, 0, false},
    Program {"reduce", ReduceCode, 1024, 0, false},
    Program {"vote", VoteCode, 64, 0, false},
    Program {"permlane", PermlaneCode, 64, 0, false},
    Program {"sdwa", SdwaCode, 64, 0, false},
    Program {"mask-scalar", MaskScalarCode, 64, 0, false},
    Program {"wave-branch", WaveBranchCode, 256, 1024, false},
    Program {"same-address", SameAddressCode, 64, 512, true},
    Program {"same-address-waves", SameAddressCode, 256, 512, true},
};

uint32_t g_failures = 0;

void Check(bool value, const std::string& what) {
	if (value) return;
	++g_failures;
	std::fprintf(stderr, "%s: FAILED: %s\n", Name, what.c_str());
}

bool Valid(const std::vector<uint32_t>& words, std::string& messages) {
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*, const spv_position_t&, const char* message) {
		messages += message;
		messages += '\n';
	});
	spvtools::ValidatorOptions validator;
	validator.SetUniformBufferStandardLayout(true);
	return tools.Validate(words.data(), words.size(), validator);
}

struct Module {
	std::array<uint32_t, 3> local_size {};
	bool                    subgroup_id      = false;
	uint32_t                sync_functions   = 0;
	uint32_t                sync_calls       = 0;
	uint32_t                workgroup_stores = 0;
};

Module Inspect(const std::vector<uint32_t>& words) {
	Module                                 module;
	std::unordered_map<uint32_t, uint32_t> pointer_class;
	std::unordered_map<uint32_t, uint32_t> value_type;
	std::unordered_set<uint32_t>           sync_functions;
	std::vector<uint32_t>                  callees;
	uint32_t function = 0, parameters = 0;
	bool     atomic_add = false, atomic_load = false, loop = false;
	for (size_t at = 5; at < words.size();) {
		const auto count  = words[at] >> 16u;
		const auto opcode = static_cast<spv::Op>(words[at] & 0xffffu);
		if (count == 0 || at + count > words.size()) break;
		const auto word = [&](uint32_t index) { return words[at + index]; };
		switch (opcode) {
			case spv::OpExecutionMode:
				if (count == 6 && word(2) == spv::ExecutionModeLocalSize) module.local_size = {word(3), word(4), word(5)};
				break;
			case spv::OpDecorate:
				if (count == 4 && word(2) == spv::DecorationBuiltIn && word(3) == spv::BuiltInSubgroupId) {
					module.subgroup_id = true;
				}
				break;
			case spv::OpTypePointer: pointer_class[word(1)] = word(2); break;
			case spv::OpVariable:
			case spv::OpAccessChain:
			case spv::OpInBoundsAccessChain: value_type[word(2)] = word(1); break;
			case spv::OpStore:
				if (const auto type = value_type.find(word(1)); type != value_type.end()) {
					const auto storage = pointer_class.find(type->second);
					module.workgroup_stores +=
					    storage != pointer_class.end() && storage->second == spv::StorageClassWorkgroup ? 1u : 0u;
				}
				break;
			case spv::OpFunction:
				function   = word(2);
				parameters = 0;
				atomic_add = atomic_load = loop = false;
				break;
			case spv::OpFunctionParameter: ++parameters; break;
			case spv::OpAtomicIAdd: atomic_add = true; break;
			case spv::OpAtomicLoad: atomic_load = true; break;
			case spv::OpLoopMerge: loop = true; break;
			case spv::OpFunctionCall: callees.push_back(word(3)); break;
			case spv::OpFunctionEnd:
				if (parameters == 2 && atomic_add && atomic_load && loop) sync_functions.insert(function);
				break;
			default: break;
		}
		at += count;
	}
	module.sync_functions = static_cast<uint32_t>(sync_functions.size());
	for (const auto callee: callees) module.sync_calls += sync_functions.contains(callee) ? 1u : 0u;
	return module;
}

std::vector<uint32_t> Compile(const Program& program, uint64_t hash, uint32_t wave_size = WaveLanes,
                              Recompiler::Spirv::Profile profile = {.maintenance8 = true, .robust_buffer_access = true}) {
	ShaderComputeInputInfo compute;
	compute.threads_num[0]     = program.threads;
	compute.threads_num[1]     = 1u;
	compute.threads_num[2]     = 1u;
	compute.lds_size_dwords    = program.lds_bytes / 4u;
	compute.wave_size          = wave_size;
	compute.host_subgroup_size = 32u;
	compute.thread_ids_num     = 1;
	compute.group_id[0]        = true;
	compute.workgroup_register = static_cast<int>(UserDataDwords);
	alignas(256) static std::array<uint32_t, 16384> output_words {};
	const auto output_address = reinterpret_cast<uintptr_t>(output_words.data());
	std::array<uint32_t, UserDataDwords> user_data {};
	user_data[4] = static_cast<uint32_t>(output_address);
	user_data[5] = static_cast<uint32_t>(output_address >> 32u) & 0xffffu;
	user_data[6] = static_cast<uint32_t>(sizeof(output_words));
	user_data[7] = (0x01016facu & ~(0x7fu << 12u)) | (20u << 12u) | (3u << 28u);
	Recompiler::CompileOptions options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = wave_size;
	options.user_data_base     = 0u;
	options.shader_hash        = hash;
	options.profile            = &profile;
	options.user_data          = user_data;
	options.input_info.compute = &compute;
	const auto source          = Recompiler::PrepareShaderSource(program.code, options);
	auto       translated      = Recompiler::TranslateProgram(source.decoded, options);
	const auto plan            = Recompiler::IR::ExtractResourcePlan(translated.program);
	const Recompiler::IR::SrtRuntime       runtime {.user_data = user_data};
	Recompiler::IR::ResourceSnapshot       snapshot;
	Recompiler::IR::ResourceSpecialization specialization;
	if (!Recompiler::IR::MaterializeResources(plan, runtime, snapshot, specialization)) {
		Check(false, std::string(program.name) + ": the program's resources were not materialized");
		return {};
	}
	auto        compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0u);
	std::string messages;
	Check(Valid(compiled.spirv, messages), std::string(program.name) + ": invalid SPIR-V: " + messages);
	return std::move(compiled.spirv);
}

std::vector<uint32_t> ComputeModule(bool derivatives) {
	std::vector<uint32_t> words {spv::MagicNumber, 0x00010600u, 0u, 7u, 0u};
	const auto put = [&](spv::Op op, std::initializer_list<uint32_t> operands, const char* text = nullptr) {
		std::vector<uint32_t> packed;
		if (text != nullptr) {
			packed.assign(std::strlen(text) / 4u + 1u, 0u);
			std::memcpy(packed.data(), text, std::strlen(text));
		}
		words.push_back(static_cast<uint32_t>((operands.size() + packed.size() + 1u) << spv::WordCountShift) | op);
		words.insert(words.end(), operands);
		words.insert(words.end(), packed.begin(), packed.end());
	};
	put(spv::OpCapability, {spv::CapabilityShader});
	if (derivatives) {
		put(spv::OpCapability, {spv::CapabilityComputeDerivativeGroupQuadsKHR});
		put(spv::OpExtension, {}, "SPV_KHR_compute_shader_derivatives");
	}
	put(spv::OpMemoryModel, {spv::AddressingModelLogical, spv::MemoryModelGLSL450});
	put(spv::OpEntryPoint, {spv::ExecutionModelGLCompute, 5u}, "main");
	put(spv::OpExecutionMode, {5u, spv::ExecutionModeLocalSize, 8u, 8u, 1u});
	if (derivatives) put(spv::OpExecutionMode, {5u, spv::ExecutionModeDerivativeGroupQuadsKHR});
	put(spv::OpTypeVoid, {1u});
	put(spv::OpTypeBool, {2u});
	put(spv::OpTypeInt, {3u, 32u, 0u});
	put(spv::OpTypeFunction, {4u, 1u});
	put(spv::OpFunction, {1u, 5u, spv::FunctionControlMaskNone, 4u});
	put(spv::OpLabel, {6u});
	put(spv::OpReturn, {});
	put(spv::OpFunctionEnd, {});
	return words;
}

std::vector<uint32_t> LoopModule(uint32_t threads, uint32_t values) {
	std::vector<uint32_t> words {spv::MagicNumber, 0x00010600u, 0u, 0u, 0u};
	uint32_t              next = 1;
	const auto put = [&](spv::Op op, std::initializer_list<uint32_t> operands, const char* text = nullptr) {
		std::vector<uint32_t> packed;
		if (text != nullptr) {
			packed.assign(std::strlen(text) / 4u + 1u, 0u);
			std::memcpy(packed.data(), text, std::strlen(text));
		}
		words.push_back(static_cast<uint32_t>((operands.size() + packed.size() + 1u) << spv::WordCountShift) | op);
		words.insert(words.end(), operands);
		words.insert(words.end(), packed.begin(), packed.end());
	};
	const auto type_void = next++, type_bool = next++, type_u32 = next++, type_function = next++, zero = next++,
	           one = next++, rounds = next++, main = next++, entry = next++, header = next++, body = next++,
	           latch = next++, merge = next++, counter = next++, counted = next++, again = next++;
	std::vector<uint32_t> carried(values), updated(values);
	for (uint32_t k = 0; k < values; k++) {
		carried[k] = next++;
		updated[k] = next++;
	}
	put(spv::OpCapability, {spv::CapabilityShader});
	put(spv::OpMemoryModel, {spv::AddressingModelLogical, spv::MemoryModelGLSL450});
	put(spv::OpEntryPoint, {spv::ExecutionModelGLCompute, main}, "main");
	put(spv::OpExecutionMode, {main, spv::ExecutionModeLocalSize, threads, 1u, 1u});
	put(spv::OpTypeVoid, {type_void});
	put(spv::OpTypeBool, {type_bool});
	put(spv::OpTypeInt, {type_u32, 32u, 0u});
	put(spv::OpTypeFunction, {type_function, type_void});
	put(spv::OpConstant, {type_u32, zero, 0u});
	put(spv::OpConstant, {type_u32, one, 1u});
	put(spv::OpConstant, {type_u32, rounds, 8u});
	put(spv::OpFunction, {type_void, main, spv::FunctionControlMaskNone, type_function});
	put(spv::OpLabel, {entry});
	put(spv::OpBranch, {header});
	put(spv::OpLabel, {header});
	put(spv::OpPhi, {type_u32, counter, zero, entry, counted, latch});
	for (uint32_t k = 0; k < values; k++) put(spv::OpPhi, {type_u32, carried[k], zero, entry, updated[k], latch});
	put(spv::OpLoopMerge, {merge, latch, spv::LoopControlMaskNone});
	put(spv::OpBranch, {body});
	put(spv::OpLabel, {body});
	for (uint32_t k = 0; k < values; k++) put(spv::OpIAdd, {type_u32, updated[k], carried[k], one});
	put(spv::OpIAdd, {type_u32, counted, counter, one});
	put(spv::OpBranch, {latch});
	put(spv::OpLabel, {latch});
	put(spv::OpULessThan, {type_bool, again, counted, rounds});
	put(spv::OpBranchConditional, {again, header, merge});
	put(spv::OpLabel, {merge});
	put(spv::OpReturn, {});
	put(spv::OpFunctionEnd, {});
	words[3] = next;
	return words;
}

void FirstLaneProfiles() {
	const Program program {"first-lane", FirstLane32Code, 64, 0, false};
	const auto compute_stage = 1u << static_cast<uint32_t>(ShaderType::Compute);
	uint64_t hash = 0x5711fa0000u;
	for (const bool stage: {false, true}) {
		for (const bool ballot: {false, true}) {
			for (const bool arithmetic: {false, true}) {
				Recompiler::Spirv::Profile profile {.maintenance8 = true, .robust_buffer_access = true};
				profile.subgroup_stages = stage ? compute_stage : 0;
				profile.subgroup_ballot = ballot;
				profile.subgroup_arithmetic = arithmetic;
				const auto words = Compile(program, ++hash, 32, profile);
				bool reduction = false, shuffle = false, arithmetic_cap = false;
				for (size_t at = 5; at < words.size(); at += words[at] >> 16u) {
					const auto op = static_cast<spv::Op>(words[at] & 0xffffu);
					reduction |= op == spv::OpGroupNonUniformBitwiseOr;
					shuffle |= op == spv::OpGroupNonUniformShuffle;
					arithmetic_cap |= op == spv::OpCapability && words[at + 1] == spv::CapabilityGroupNonUniformArithmetic;
				}
				const bool expected = stage && ballot && arithmetic;
				Check(reduction == expected && shuffle != expected && arithmetic_cap == expected,
					  "ReadFirstLane uses the stage's advertised subgroup operations");
			}
		}
	}
}

void RegisterRelief() {
	struct Shape {
		uint32_t threads;
		uint32_t values;
		bool     split;
	};
	for (const auto& shape: {Shape {256u, 47u, true}, Shape {512u, 47u, true}, Shape {256u, 7u, false},
	                         Shape {1024u, 47u, false}, Shape {64u, 7u, true}}) {
		auto        module = LoopModule(shape.threads, shape.values);
		const auto  label  = std::to_string(shape.threads) + " threads, a loop carrying " + std::to_string(shape.values + 1u) +
		                     " values";
		std::string messages;
		Check(Valid(module, messages), label + ": invalid input module: " + messages);
		std::string refusal;
		const bool  split = Recompiler::Spirv::SplitWaveAcrossSubgroups(module, refusal);
		std::printf("%s: %s: %s\n", Name, label.c_str(), split ? "split" : ("kept in lane pairs: " + refusal).c_str());
		if (!shape.split) {
			Check(!split && refusal.find("without registers to gain") != std::string::npos,
			      label + ": a group of several waves stays in lane pairs unless the split gives its lanes registers they need");
			continue;
		}
		messages.clear();
		const auto inspected = Inspect(module);
		Check(split && inspected.local_size == std::array<uint32_t, 3> {shape.threads, 1u, 1u} && inspected.subgroup_id &&
		          inspected.sync_functions == (shape.threads > WaveLanes ? 1u : 0u) && Valid(module, messages),
		      label + ": the split runs one invocation per lane: " + refusal + messages);
	}
}

void ComputeDerivatives() {
	for (const bool derivatives: {false, true}) {
		auto        module = ComputeModule(derivatives);
		const auto  label  = std::string(derivatives ? "8x8 with compute derivatives" : "8x8 without compute derivatives");
		std::string messages;
		Check(Valid(module, messages), label + ": invalid input module: " + messages);
		std::string refusal;
		const bool  split = Recompiler::Spirv::SplitWaveAcrossSubgroups(module, refusal);
		std::printf("%s: %s: %s\n", Name, label.c_str(), split ? "split" : ("kept in lane pairs: " + refusal).c_str());
		if (derivatives) {
			Check(!split, label + ": derivative quads follow the 2D workgroup layout, which the split flattens");
			continue;
		}
		messages.clear();
		Check(split && Inspect(module).local_size == std::array<uint32_t, 3> {64u, 1u, 1u} && Valid(module, messages),
		      label + ": the split runs the group flat on 32-wide subgroups: " + refusal + messages);
	}
}

std::vector<uint32_t> HelperCallModule(bool helper_reads_wg, bool divergent_wg_write, bool guard_elect_with_result) {
	std::vector<uint32_t> words {spv::MagicNumber, 0x00010600u, 0u, 0u, 0u};
	uint32_t              next = 1;
	const auto put = [&](spv::Op op, std::initializer_list<uint32_t> operands, const char* text = nullptr) {
		std::vector<uint32_t> packed;
		if (text != nullptr) {
			packed.assign(std::strlen(text) / 4u + 1u, 0u);
			std::memcpy(packed.data(), text, std::strlen(text));
		}
		words.push_back(static_cast<uint32_t>((operands.size() + packed.size() + 1u) << spv::WordCountShift) | op);
		words.insert(words.end(), operands);
		words.insert(words.end(), packed.begin(), packed.end());
	};
	const auto type_void = next++, type_bool = next++, type_u32 = next++, type_f32 = next++,
	           type_u32_fn = next++, type_void_fn = next++, type_v4u32 = next++, type_v2i32 = next++,
	           type_img = next++, type_ptr_uc_img = next++, type_ptr_in_u32 = next++,
	           type_wg_arr = next++, type_ptr_wg_arr = next++, type_ptr_wg_u32 = next++,
	           type_ssbo_arr = next++, type_ssbo_struct = next++, type_ptr_ssbo_struct = next++,
	           type_ptr_ssbo_u32 = next++;
	const auto zero = next++, one = next++, c64 = next++, wg_var = next++, ssbo_var = next++,
	           img_var = next++, lii_var = next++, scope_sub = next++, c_v2zero = next++;
	const auto helper_fn = next++, helper_arg = next++, helper_lbl = next++, helper_ptr = next++,
	           helper_val = next++, helper_img = next++, helper_fetch = next++, helper_ext = next++,
	           helper_sum = next++;
	const auto main_fn = next++, entry_lbl = next++, lane_val = next++, cond = next++,
	           then_lbl = next++, merge_lbl = next++, call_res = next++, wg_ptr = next++,
	           elec_cond = next++, elec_then = next++, elec_merge = next++, elec_res = next++;
	put(spv::OpCapability, {spv::CapabilityShader});
	put(spv::OpCapability, {spv::CapabilityGroupNonUniform});
	put(spv::OpMemoryModel, {spv::AddressingModelLogical, spv::MemoryModelGLSL450});
	const size_t ep_header = words.size();
	put(spv::OpEntryPoint, {spv::ExecutionModelGLCompute, main_fn}, "main");
	words.insert(words.end(), {lii_var, wg_var, ssbo_var, img_var});
	words[ep_header] = (words[ep_header] & spv::OpCodeMask) |
	                   (static_cast<uint32_t>(words.size() - ep_header) << spv::WordCountShift);
	put(spv::OpExecutionMode, {main_fn, spv::ExecutionModeLocalSize, 64u, 1u, 1u});
	put(spv::OpDecorate, {lii_var, spv::DecorationBuiltIn, spv::BuiltInLocalInvocationIndex});
	put(spv::OpDecorate, {type_ssbo_arr, spv::DecorationArrayStride, 4u});
	put(spv::OpMemberDecorate, {type_ssbo_struct, 0u, spv::DecorationOffset, 0u});
	put(spv::OpDecorate, {type_ssbo_struct, spv::DecorationBlock});
	put(spv::OpDecorate, {ssbo_var, spv::DecorationDescriptorSet, 0u});
	put(spv::OpDecorate, {ssbo_var, spv::DecorationBinding, 0u});
	put(spv::OpDecorate, {img_var, spv::DecorationDescriptorSet, 0u});
	put(spv::OpDecorate, {img_var, spv::DecorationBinding, 1u});
	put(spv::OpTypeVoid, {type_void});
	put(spv::OpTypeBool, {type_bool});
	put(spv::OpTypeInt, {type_u32, 32u, 0u});
	put(spv::OpTypeFloat, {type_f32, 32u});
	put(spv::OpTypeFunction, {type_u32_fn, type_u32, type_u32});
	put(spv::OpTypeFunction, {type_void_fn, type_void});
	put(spv::OpTypeVector, {type_v4u32, type_u32, 4u});
	put(spv::OpTypeVector, {type_v2i32, type_u32, 2u});
	put(spv::OpTypeImage, {type_img, type_u32, spv::Dim2D, 0u, 0u, 0u, 1u, spv::ImageFormatUnknown});
	put(spv::OpTypePointer, {type_ptr_uc_img, spv::StorageClassUniformConstant, type_img});
	put(spv::OpTypePointer, {type_ptr_in_u32, spv::StorageClassInput, type_u32});
	put(spv::OpConstant, {type_u32, zero, 0u});
	put(spv::OpConstant, {type_u32, one, 1u});
	put(spv::OpConstant, {type_u32, c64, 64u});
	put(spv::OpConstant, {type_u32, scope_sub, spv::ScopeSubgroup});
	put(spv::OpConstantComposite, {type_v2i32, c_v2zero, zero, zero});
	put(spv::OpTypeArray, {type_wg_arr, type_u32, c64});
	put(spv::OpTypePointer, {type_ptr_wg_arr, spv::StorageClassWorkgroup, type_wg_arr});
	put(spv::OpTypePointer, {type_ptr_wg_u32, spv::StorageClassWorkgroup, type_u32});
	put(spv::OpTypeRuntimeArray, {type_ssbo_arr, type_u32});
	put(spv::OpTypeStruct, {type_ssbo_struct, type_ssbo_arr});
	put(spv::OpTypePointer, {type_ptr_ssbo_struct, spv::StorageClassStorageBuffer, type_ssbo_struct});
	put(spv::OpTypePointer, {type_ptr_ssbo_u32, spv::StorageClassStorageBuffer, type_u32});
	put(spv::OpVariable, {type_ptr_wg_arr, wg_var, spv::StorageClassWorkgroup});
	put(spv::OpVariable, {type_ptr_ssbo_struct, ssbo_var, spv::StorageClassStorageBuffer});
	put(spv::OpVariable, {type_ptr_uc_img, img_var, spv::StorageClassUniformConstant});
	put(spv::OpVariable, {type_ptr_in_u32, lii_var, spv::StorageClassInput});
	put(spv::OpFunction, {type_u32, helper_fn, spv::FunctionControlDontInlineMask, type_u32_fn});
	put(spv::OpFunctionParameter, {type_u32, helper_arg});
	put(spv::OpLabel, {helper_lbl});
	if (helper_reads_wg) {
		put(spv::OpAccessChain, {type_ptr_wg_u32, helper_ptr, wg_var, helper_arg});
		put(spv::OpLoad, {type_u32, helper_val, helper_ptr});
	} else {
		put(spv::OpAccessChain, {type_ptr_ssbo_u32, helper_ptr, ssbo_var, zero, helper_arg});
		put(spv::OpLoad, {type_u32, helper_val, helper_ptr});
	}
	put(spv::OpLoad, {type_img, helper_img, img_var});
	put(spv::OpImageFetch, {type_v4u32, helper_fetch, helper_img, c_v2zero, spv::ImageOperandsLodMask, zero});
	put(spv::OpCompositeExtract, {type_u32, helper_ext, helper_fetch, 0u});
	put(spv::OpIAdd, {type_u32, helper_sum, helper_val, helper_ext});
	put(spv::OpReturnValue, {helper_sum});
	put(spv::OpFunctionEnd, {});
	put(spv::OpFunction, {type_void, main_fn, spv::FunctionControlMaskNone, type_void_fn});
	put(spv::OpLabel, {entry_lbl});
	put(spv::OpLoad, {type_u32, lane_val, lii_var});
	if (divergent_wg_write) {
		put(spv::OpIEqual, {type_bool, cond, lane_val, zero});
		put(spv::OpSelectionMerge, {merge_lbl, spv::SelectionControlMaskNone});
		put(spv::OpBranchConditional, {cond, then_lbl, merge_lbl});
		put(spv::OpLabel, {then_lbl});
		put(spv::OpFunctionCall, {type_u32, call_res, helper_fn, zero});
		put(spv::OpAccessChain, {type_ptr_wg_u32, wg_ptr, wg_var, zero});
		put(spv::OpStore, {wg_ptr, call_res});
		put(spv::OpBranch, {merge_lbl});
		put(spv::OpLabel, {merge_lbl});
	}
	if (guard_elect_with_result) {
		put(spv::OpFunctionCall, {type_u32, call_res, helper_fn, zero});
		put(spv::OpIEqual, {type_bool, elec_cond, call_res, zero});
		put(spv::OpSelectionMerge, {elec_merge, spv::SelectionControlMaskNone});
		put(spv::OpBranchConditional, {elec_cond, elec_then, elec_merge});
		put(spv::OpLabel, {elec_then});
		put(spv::OpGroupNonUniformElect, {type_bool, elec_res, scope_sub});
		put(spv::OpBranch, {elec_merge});
		put(spv::OpLabel, {elec_merge});
	}
	put(spv::OpReturn, {});
	put(spv::OpFunctionEnd, {});
	words[3] = next;
	return words;
}

void HelperCallsInDivergentWorkgroupRegion() {
	{
		auto        module = HelperCallModule(false, true, false);
		std::string messages;
		Check(Valid(module, messages), "non-workgroup helper in divergent wg write: invalid input: " + messages);
		std::string refusal;
		const bool  split = Recompiler::Spirv::SplitWaveAcrossSubgroups(module, refusal);
		messages.clear();
		Check(split && Valid(module, messages),
		      "non-workgroup helper in divergent wg write should split: " + refusal + messages);
	}
	{
		auto        module = HelperCallModule(true, true, false);
		std::string messages;
		Check(Valid(module, messages), "workgroup-reading helper in divergent wg write: invalid input: " + messages);
		std::string refusal;
		const bool  split = Recompiler::Spirv::SplitWaveAcrossSubgroups(module, refusal);
		Check(!split && refusal.find("call that may read workgroup memory") != std::string::npos,
		      "workgroup-reading helper in divergent wg write must refuse, got: " + refusal);
	}
	{
		auto        module = HelperCallModule(false, false, true);
		std::string messages;
		Check(Valid(module, messages), "uniform read-only image helper guarding subgroup op: invalid input: " + messages);
		std::string refusal;
		const bool  split = Recompiler::Spirv::SplitWaveAcrossSubgroups(module, refusal);
		messages.clear();
		Check(split && Valid(module, messages),
		      "uniform read-only image helper guarding subgroup op should split: " + refusal + messages);
	}
}

}

int main() {
	uint64_t hash = 0x5711c0de00u;
	for (const auto& program: Programs) {
		const auto words = Compile(program, ++hash);
		if (words.empty()) continue;
		const auto module = Inspect(words);
		const bool waves  = program.threads > WaveLanes;
		std::printf("%s: %s: local size %u, halves sync functions %u, calls %u, workgroup stores %u\n", Name, program.name,
		            module.local_size[0], module.sync_functions, module.sync_calls, module.workgroup_stores);
		if (waves && !program.same_address_store) {
			Check(module.local_size == std::array<uint32_t, 3> {program.threads / 2u, 1u, 1u} && module.sync_functions == 0u,
			      std::string(program.name) +
			          ": a group of several waves whose loops carry few values stays in lane pairs, with no halves to wait on");
			continue;
		}
		Check(module.local_size == std::array<uint32_t, 3> {program.threads, 1u, 1u} && module.subgroup_id,
		      std::string(program.name) + ": the workgroup runs one invocation per guest lane on 32-wide subgroups");
		Check(waves ? module.sync_functions == 1u && module.sync_calls != 0u : module.sync_functions == 0u,
		      std::string(program.name) +
		          (waves ? ": a group of several waves whose lanes store to one LDS word stays split, the last lane winning"
		                 : ": a one-wave workgroup synchronizes its halves with workgroup barriers"));
		if (program.same_address_store) {
			Check(module.workgroup_stores >= 2u,
			      std::string(program.name) + ": the wave's store to one LDS word goes through the exchange first");
		}
	}
	FirstLaneProfiles();
	ComputeDerivatives();
	RegisterRelief();
	HelperCallsInDivergentWorkgroupRegion();
	if (g_failures != 0) return 1;
	std::printf("%s: ok\n", Name);
	return 0;
}
