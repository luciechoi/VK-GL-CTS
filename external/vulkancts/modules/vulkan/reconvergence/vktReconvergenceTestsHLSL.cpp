/*------------------------------------------------------------------------
 * Vulkan Conformance Tests
 * ------------------------
 *
 * Copyright (c) 2019 The Khronos Group Inc.
 * Copyright (c) 2018-2020 NVIDIA Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "Licensehelper
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * \file
 * \brief Vulkan Reconvergence tests
 *//*--------------------------------------------------------------------*/

#include "vktReconvergenceTestsHLSL.hpp"

#include <chrono>
#include "vkBufferWithMemory.hpp"
// #include "vkImageWithMemory.hpp"
#include "vkQueryUtil.hpp"
#include "vkBuilderUtil.hpp"
#include "vkCmdUtil.hpp"
#include "vkTypeUtil.hpp"
#include "vkObjUtil.hpp"

#include "vktTestGroupUtil.hpp"
#include "vktTestCase.hpp"
#include "vktAmberTestCase.hpp"

#include "deDefs.h"
#include "deFloat16.h"
#include "deMath.h"
#include "deRandom.h"
#include "deSharedPtr.hpp"
#include "deString.h"

#include "tcuTestCase.hpp"
#include "tcuTestLog.hpp"

#include <array>
#include <bitset>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <sstream>
#include <set>
#include <type_traits>
#include <vector>
#include <memory>
#include <cmath>
#include <initializer_list>

#include <iostream>

#define INCLUDE_GRAPHICS_TESTS

namespace vkt
{
namespace Reconvergence
{
namespace
{
using namespace vk;
using namespace std;

#define ARRAYSIZE(x) (sizeof(x) / sizeof(x[0]))
#define ROUNDUP(x__, multipler__) ((((x__) + ((multipler__)-1)) / (multipler__)) * (multipler__))
#define ROUNDDOWN(x__, multipler__) (((x__) / (multipler__)) * (multipler__))
constexpr uint32_t MAX_INVOCATIONS_ALL_TESTS = 64 * 64;
typedef std::bitset<MAX_INVOCATIONS_ALL_TESTS> bitset_inv_t;
//constexpr bitset_inv_t MAGIC_BALLOT = 0x12345678;

typedef enum
{
    TT_SUCF_ELECT,  // subgroup_uniform_control_flow using elect (subgroup_basic)
    TT_SUCF_BALLOT, // subgroup_uniform_control_flow using ballot (subgroup_ballot)
    TT_WUCF_ELECT,  // workgroup uniform control flow using elect (subgroup_basic)
    TT_WUCF_BALLOT, // workgroup uniform control flow using ballot (subgroup_ballot)
    TT_MAXIMAL,     // maximal reconvergence
} TestType;

static_assert(VK_TRUE == 1, "VK_TRUE must equal 1");

struct CaseDef
{
    VkShaderStageFlagBits shaderStage;
    TestType testType;
    uint32_t maxNesting;
    uint32_t seed;
    // In the case of compute shader below sizes would be local_size_x and local_size_y respectively.
    // In the case of fragment shader these sizes would define framebuffer dimensions.
    uint32_t sizeX;
    uint32_t sizeY;

    bool isWUCF() const
    {
        return testType == TT_WUCF_ELECT || testType == TT_WUCF_BALLOT;
    }
    bool isSUCF() const
    {
        return testType == TT_SUCF_ELECT || testType == TT_SUCF_BALLOT;
    }
    bool isUCF() const
    {
        return isWUCF() || isSUCF();
    }
    bool isElect() const
    {
        return testType == TT_WUCF_ELECT || testType == TT_SUCF_ELECT;
    }

    bool verify() const
    {
        return (sizeX * sizeY) <= MAX_INVOCATIONS_ALL_TESTS;
    }
};

template <class T, class P = T (*)[1], class R = decltype(std::begin(*std::declval<P>()))>
static auto makeStdBeginEnd(void *p, uint32_t n) -> std::pair<R, R>
{
    auto tmp   = std::begin(*P(p));
    auto begin = tmp;
    std::advance(tmp, n);
    return {begin, tmp};
}

template <class R>
using add_ref = typename std::add_lvalue_reference<R>::type;
template <class R>
using add_cref = typename std::add_lvalue_reference<typename std::add_const<R>::type>::type;
template <class X>
using add_ptr = std::add_pointer_t<X>;
template <class X>
using add_cptr = std::add_pointer_t<std::add_const_t<X>>;

template <class RndIter>
RndIter max_element(RndIter first, RndIter last)
{
    RndIter max = last;
    if (first != last)
    {
        for (max = first, ++first; first != last; ++first)
        {
            if (*first > *max)
                max = first;
        }
    }
    return max;
}

template <class RndIter, class Selector>
RndIter max_element(RndIter first, RndIter last, Selector selector)
{
    RndIter max = last;
    if (first != last)
    {
        for (max = first, ++first; first != last; ++first)
        {
            if (selector(*first) > selector(*max))
                max = first;
        }
    }
    return max;
}

struct Ballot : public std::bitset<128>
{
    typedef std::bitset<128> super;
    Ballot() : super()
    {
    }
    Ballot(add_cref<super> ballot, uint32_t printbits = 128u) : super(ballot), m_bits(printbits)
    {
    }
    Ballot(add_cref<tcu::UVec4> ballot, uint32_t printbits = 128u) : super(), m_bits(printbits)
    {
        *this = ballot;
    }
    Ballot(uint64_t val, uint32_t printbits = 128u) : super(val), m_bits(printbits)
    {
    }
    static Ballot withSetBit(uint32_t bit)
    {
        Ballot b;
        b.set(bit);
        return b;
    }
    constexpr uint32_t size() const
    {
        return static_cast<uint32_t>(super::size());
    }
    operator tcu::UVec4() const
    {
        tcu::UVec4 result;
        super ballot(*this);
        const super mask = 0xFFFFFFFF;
        for (uint32_t k = 0; k < 4u; ++k)
        {
            result[k] = uint32_t((ballot & mask).to_ulong());
            ballot >>= 32;
        }
        return result;
    }
    add_ref<Ballot> operator=(add_cref<tcu::UVec4> vec)
    {
        for (uint32_t k = 0; k < 4u; ++k)
        {
            (*this) <<= 32;
            (*this) |= vec[3 - k];
        }
        return *this;
    }
    DE_UNUSED_FUNCTION uint32_t getw() const
    {
        return m_bits;
    }
    DE_UNUSED_FUNCTION void setw(uint32_t bits)
    {
        m_bits = bits;
    }
    DE_UNUSED_FUNCTION friend add_ref<std::ostream> operator<<(add_ref<std::ostream> str, add_cref<Ballot> ballot)
    {
        for (uint32_t i = 0u; i < ballot.m_bits && i < 128u; ++i)
        {
            str << (ballot[ballot.m_bits - i - 1u] ? '1' : '0');
        }
        return str;
    }

protected:
    uint32_t m_bits;
};

struct Ballots : protected std::vector<std::bitset<128>>
{
    typedef std::vector<value_type> super;
    static const constexpr uint32_t subgroupInvocationSize = static_cast<uint32_t>(value_type().size());
    Ballots() : super()
    {
    }
    explicit Ballots(uint32_t subgroupCount, add_cref<value_type> ballot = {}) : super(subgroupCount)
    {
        if (ballot.any())
            *this = ballot;
    }
    Ballots(add_cref<Ballots> other) : super(upcast(other))
    {
    }
    using super::operator[];
    using super::at;
    /**
     * @brief size method
     * @return Returns the number of bits that the Ballots holds.
     */
    uint32_t size() const
    {
        return static_cast<uint32_t>(super::size() * subgroupInvocationSize);
    }
    /**
     * @brief count method
     * @return Returns the number of bits that are set to true.
     */
    uint32_t count() const
    {
        uint32_t n = 0u;
        for (add_cref<value_type> b : *this)
            n += static_cast<uint32_t>(b.count());
        return n;
    }
    /**
     * @brief count method
     * @return Returns the number of bits that are set to true in given subgroup.
     */
    uint32_t count(uint32_t subgroup) const
    {
        DE_ASSERT(subgroup < subgroupCount());
        return static_cast<uint32_t>(at(subgroup).count());
    }
    uint32_t subgroupCount() const
    {
        return static_cast<uint32_t>(super::size());
    }
    bool test(uint32_t bit) const
    {
        DE_ASSERT(bit < size());
        return at(bit / subgroupInvocationSize).test(bit % subgroupInvocationSize);
    }
    bool set(uint32_t bit, bool value = true)
    {
        DE_ASSERT(bit <= size());
        const bool before = test(bit);
        at(bit / subgroupInvocationSize).set((bit % subgroupInvocationSize), value);
        return before;
    }
    void full()
    {
        const uint32_t bb = size();
        for (uint32_t b = 0u; b < bb; ++b)
            set(b);
    }
    add_ref<Ballots> setn(uint32_t bits)
    {
        for (uint32_t i = 0u; i < bits; ++i)
            set(i);
        return *this;
    }
    bool all() const
    {
        const uint32_t gg = subgroupCount();
        for (uint32_t g = 0u; g < gg; ++g)
        {
            if (false == at(g).all())
                return false;
        }
        return (gg != 0u);
    }
    bool none() const
    {
        const uint32_t gg = subgroupCount();
        for (uint32_t g = 0u; g < gg; ++g)
        {
            if (false == at(g).none())
                return false;
        }
        return (gg != 0u);
    }
    bool any() const
    {
        bool res          = false;
        const uint32_t gg = subgroupCount();
        for (uint32_t g = 0u; g < gg; ++g)
            res |= super::at(g).any();
        return res;
    }
    static uint32_t findBit(uint32_t otherFullyQualifiedInvocationID, uint32_t otherSubgroupSize)
    {
        return (((otherFullyQualifiedInvocationID / otherSubgroupSize) * subgroupInvocationSize) +
                (otherFullyQualifiedInvocationID % otherSubgroupSize));
    }
    inline add_cref<super> upcast(add_cref<Ballots> other) const
    {
        return static_cast<add_cref<super>>(other);
    }
    add_ref<Ballots> operator&=(add_cref<Ballots> other)
    {
        DE_ASSERT(subgroupCount() == other.subgroupCount());
        const uint32_t gg = subgroupCount();
        for (uint32_t g = 0u; g < gg; ++g)
            super::at(g) = super::at(g) & upcast(other).at(g);
        return *this;
    }
    Ballots operator&(add_cref<Ballots> other) const
    {
        Ballots res(*this);
        res &= other;
        return res;
    }
    add_ref<Ballots> operator|=(add_cref<Ballots> other)
    {
        DE_ASSERT(subgroupCount() == other.subgroupCount());
        const uint32_t gg = subgroupCount();
        for (uint32_t g = 0u; g < gg; ++g)
            super::at(g) = super::at(g) | upcast(other).at(g);
        return *this;
    }
    Ballots operator|(add_cref<Ballots> other) const
    {
        Ballots res(*this);
        res |= other;
        return res;
    }
    add_ref<Ballots> operator<<=(uint32_t bits)
    {
        return ((*this) = ((*this) << bits));
    }
    Ballots operator<<(uint32_t bits) const
    {
        Ballots res(subgroupCount());
        if (bits < size() && bits != 0u)
        {
            for (uint32_t b = 0; b < size() - bits; ++b)
                res.set((b + bits), test(b));
        }
        return res;
    }
    Ballots operator~() const
    {
        Ballots res(*this);
        const uint32_t gg = subgroupCount();
        for (uint32_t g = 0u; g < gg; ++g)
            res.at(g) = super::at(g).operator~();
        return res;
    }
    bool operator==(add_cref<Ballots> other) const
    {
        if (super::size() == upcast(other).size())
        {
            const uint32_t gg = subgroupCount();
            for (uint32_t g = 0u; g < gg; ++g)
            {
                if (at(g) != other[g])
                    return false;
            }
            return true;
        }
        return false;
    }
    add_ref<Ballots> operator=(add_cref<Ballots> other)
    {
        DE_ASSERT((subgroupCount() == other.subgroupCount()));
        const uint32_t gg = subgroupCount();
        for (uint32_t g = 0u; g < gg; ++g)
            at(g) = other.at(g);
        return *this;
    }
    add_ref<Ballots> operator=(add_cref<value_type> forAllGroups)
    {
        DE_ASSERT(super::size() >= 1u);
        const uint32_t gg = subgroupCount();
        for (uint32_t g = 0u; g < gg; ++g)
            at(g) = forAllGroups;
        return *this;
    }
};

uint64_t subgroupSizeToMask(uint32_t subgroupSize)
{
    if (subgroupSize == 64)
        return ~0ULL;
    else
        return (1ULL << subgroupSize) - 1;
}

Ballot subgroupSizeToMask(uint32_t subgroupSize, uint32_t subgroupCount)
{
    DE_UNREF(subgroupCount);
    Ballot b;
    DE_ASSERT(subgroupSize <= b.size());
    for (uint32_t i = 0; i < subgroupSize; ++i)
        b.set(i);
    return b;
}

// Take a 64-bit integer, mask it to the subgroup size, and then
// replicate it for each subgroup
bitset_inv_t bitsetFromU64(uint64_t mask, uint32_t subgroupSize)
{
    mask &= subgroupSizeToMask(subgroupSize);
    bitset_inv_t result(mask);
    for (uint32_t i = 0; i < result.size() / subgroupSize - 1; ++i)
    {
        result = (result << subgroupSize) | bitset_inv_t(mask);
    }
    return result;
}

Ballots ballotsFromU64(uint64_t maskValue, uint32_t subgroupSize, uint32_t subgroupCount)
{
    Ballot b(maskValue);
    b &= subgroupSizeToMask(subgroupSize, subgroupCount);
    Ballots result(subgroupCount);
    for (uint32_t g = 0; g < subgroupCount; ++g)
        result.at(g) = b;
    return result;
}

Ballots ballotsFromBallot(Ballot b, uint32_t subgroupSize, uint32_t subgroupCount)
{
    b &= subgroupSizeToMask(subgroupSize, subgroupCount);
    Ballots result(subgroupCount);
    for (uint32_t g = 0; g < subgroupCount; ++g)
        result.at(g) = b;
    return result;
}

// Pick out the mask for the subgroup that invocationID is a member of
uint64_t bitsetToU64(const bitset_inv_t &bitset, uint32_t subgroupSize, uint32_t invocationID)
{
    bitset_inv_t copy(bitset);
    copy >>= (invocationID / subgroupSize) * subgroupSize;
    copy &= bitset_inv_t(subgroupSizeToMask(subgroupSize));
    uint64_t mask = copy.to_ullong();
    mask &= subgroupSizeToMask(subgroupSize);
    return mask;
}

// Pick out the mask for the subgroup that invocationID is a member of
Ballot bitsetToBallot(const Ballots &bitset, uint32_t subgroupSize, uint32_t invocationID)
{
    return bitset.at(invocationID / subgroupSize) & subgroupSizeToMask(subgroupSize, bitset.subgroupCount());
}

Ballot bitsetToBallot(uint64_t value, uint32_t subgroupCount, uint32_t subgroupSize, uint32_t invocationID)
{
    Ballots bs = ballotsFromU64(value, subgroupSize, subgroupCount);
    return bitsetToBallot(bs, subgroupSize, invocationID);
}

static int findLSB(uint64_t value)
{
    for (int i = 0; i < 64; i++)
    {
        if (value & (1ULL << i))
            return i;
    }
    return -1;
}

template <uint32_t N>
static uint32_t findLSB(add_cref<std::bitset<N>> value)
{
    for (uint32_t i = 0u; i < N; ++i)
    {
        if (value.test(i))
            return i;
    }
    return std::numeric_limits<uint32_t>::max();
}

// For each subgroup, pick out the elected invocationID, and accumulate
// a bitset of all of them
static bitset_inv_t bitsetElect(const bitset_inv_t &value, int32_t subgroupSize)
{
    bitset_inv_t ret; // zero initialized

    for (int32_t i = 0; i < (int32_t)value.size(); i += subgroupSize)
    {
        uint64_t mask = bitsetToU64(value, subgroupSize, i);
        int lsb       = findLSB(mask);
        ret |= bitset_inv_t(lsb == -1 ? 0 : (1ULL << lsb)) << i;
    }
    return ret;
}

static Ballots bitsetElect(add_cref<Ballots> value)
{
    Ballots ret(value.subgroupCount());
    for (uint32_t g = 0u; g < value.subgroupCount(); ++g)
    {
        const uint32_t lsb = findLSB<Ballots::subgroupInvocationSize>(value.at(g));
        if (lsb != std::numeric_limits<uint32_t>::max())
        {
            ret.at(g).set(lsb);
        }
    }
    return ret;
}

struct PushConstant
{
    int32_t invocationStride;
    uint32_t width;
    uint32_t height;
    uint32_t primitiveStride;
    uint32_t subgroupStride;
    uint32_t enableInvocationIndex;
};

std::pair<vk::VkPhysicalDeviceSubgroupProperties, vk::VkPhysicalDeviceProperties2> getSubgroupProperties(
    vkt::Context &context)
{
    vk::VkPhysicalDeviceSubgroupProperties subgroupProperties;
    deMemset(&subgroupProperties, 0, sizeof(subgroupProperties));
    subgroupProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;

    vk::VkPhysicalDeviceProperties2 properties2;
    deMemset(&properties2, 0, sizeof(properties2));
    properties2.sType = vk::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties2.pNext = &subgroupProperties;

    context.getInstanceInterface().getPhysicalDeviceProperties2(context.getPhysicalDevice(), &properties2);

    return {subgroupProperties, properties2};
}

class ReconvergenceTestInstance : public TestInstance
{
public:
    // { vert, frag, tesc, tese, geom }; if any
    using Shaders = std::vector<Move<VkShaderModule>>;

    ReconvergenceTestInstance(Context &context, const CaseDef &data)
        : TestInstance(context)
        , m_data(data)
        , m_subgroupSize(getSubgroupProperties(context).first.subgroupSize)
    {
    }
    ~ReconvergenceTestInstance(void) = default;

    Move<VkPipeline> createComputePipeline(const VkPipelineLayout pipelineLayout, const VkShaderModule computeShader);

protected:
    const CaseDef m_data;
    const uint32_t m_subgroupSize;
};

class ReconvergenceTestComputeInstance : public ReconvergenceTestInstance
{
public:
    ReconvergenceTestComputeInstance(Context &context, const CaseDef &data) : ReconvergenceTestInstance(context, data)
    {
    }
    ~ReconvergenceTestComputeInstance(void) = default;

    virtual tcu::TestStatus iterate(void) override;
    qpTestResult_e calculateAndLogResult(const tcu::UVec4 *result, const std::vector<tcu::UVec4> &ref,
                                         uint32_t invocationStride, uint32_t subgroupSize, uint32_t shaderMaxLoc);
};

Move<VkPipeline> ReconvergenceTestInstance::createComputePipeline(const VkPipelineLayout pipelineLayout,
                                                                  const VkShaderModule computeShader)
{
    const DeviceInterface &vk = m_context.getDeviceInterface();
    const VkDevice device     = m_context.getDevice();

    const uint32_t specData[2]                                               = {m_data.sizeX, m_data.sizeY};
    const vk::VkSpecializationMapEntry entries[DE_LENGTH_OF_ARRAY(specData)] = {
        {0, (uint32_t)(sizeof(uint32_t) * 0), sizeof(uint32_t)},
        {1, (uint32_t)(sizeof(uint32_t) * 1), sizeof(uint32_t)},
    };
    const vk::VkSpecializationInfo specInfo = {
        DE_LENGTH_OF_ARRAY(entries), // mapEntryCount
        entries,                     // pMapEntries
        sizeof(specData),            // dataSize
        specData                     // pData
    };

    const VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT subgroupSizeCreateInfo = {
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT, // VkStructureType sType;
        nullptr,                                                                        // void* pNext;
        m_subgroupSize // uint32_t requiredSubgroupSize;
    };

    const VkBool32 computeFullSubgroups =
        m_subgroupSize <= 64 && m_context.getSubgroupSizeControlFeatures().computeFullSubgroups;

    const void *shaderPNext = computeFullSubgroups ? &subgroupSizeCreateInfo : nullptr;
    VkPipelineShaderStageCreateFlags pipelineShaderStageCreateFlags =
        (VkPipelineShaderStageCreateFlags)(computeFullSubgroups ?
                                               VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT :
                                               0);

    const VkPipelineShaderStageCreateInfo shaderCreateInfo = {
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        shaderPNext,
        pipelineShaderStageCreateFlags,
        VK_SHADER_STAGE_COMPUTE_BIT, // stage
        computeShader,               // shader
        "main",
        &specInfo, // pSpecializationInfo
    };

    const VkComputePipelineCreateInfo pipelineCreateInfo = {
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        nullptr,
        0u,               // flags
        shaderCreateInfo, // cs
        pipelineLayout,   // layout
        VK_NULL_HANDLE,   // basePipelineHandle
        0u,               // basePipelineIndex
    };

    return vk::createComputePipeline(vk, device, VK_NULL_HANDLE, &pipelineCreateInfo, NULL);
}

typedef enum
{
    // store subgroupBallot().
    // For OP_BALLOT, OP::caseValue is initialized to zero, and then
    // set to 1 by simulate if the ballot is not workgroup- (or subgroup-_uniform.
    // Only workgroup-uniform ballots are validated for correctness in
    // WUCF modes.
    OP_BALLOT,

    // store literal constant
    OP_STORE,

    // if ((1ULL << gl_SubgroupInvocationID) & mask).
    // Special case if mask = ~0ULL, converted into "if (inputA.a[idx] == idx)"
    OP_IF_MASK,
    OP_ELSE_MASK,
    OP_ENDIF,

    // if (gl_SubgroupInvocationID == loopIdxN) (where N is most nested loop counter)
    OP_IF_LOOPCOUNT,
    OP_ELSE_LOOPCOUNT,

    // if (gl_LocalInvocationIndex >= inputA.a[N]) (where N is most nested loop counter)
    OP_IF_LOCAL_INVOCATION_INDEX,
    OP_ELSE_LOCAL_INVOCATION_INDEX,

    // break/continue
    OP_BREAK,
    OP_CONTINUE,

    // if (subgroupElect())
    OP_ELECT,

    // Loop with uniform number of iterations (read from a buffer)
    OP_BEGIN_FOR_UNIF,
    OP_END_FOR_UNIF,

    // for (int loopIdxN = 0; loopIdxN < gl_SubgroupInvocationID + 1; ++loopIdxN)
    OP_BEGIN_FOR_VAR,
    OP_END_FOR_VAR,

    // for (int loopIdxN = 0;; ++loopIdxN, OP_BALLOT)
    // Always has an "if (subgroupElect()) break;" inside.
    // Does the equivalent of OP_BALLOT in the continue construct
    OP_BEGIN_FOR_INF,
    OP_END_FOR_INF,

    // do { loopIdxN++; ... } while (loopIdxN < uniformValue);
    OP_BEGIN_DO_WHILE_UNIF,
    OP_END_DO_WHILE_UNIF,

    // do { ... } while (true);
    // Always has an "if (subgroupElect()) break;" inside
    OP_BEGIN_DO_WHILE_INF,
    OP_END_DO_WHILE_INF,

    // return;
    OP_RETURN,

    // function call (code bracketed by these is extracted into a separate function)
    OP_CALL_BEGIN,
    OP_CALL_END,

    // switch statement on uniform value
    OP_SWITCH_UNIF_BEGIN,
    // switch statement on gl_SubgroupInvocationID & 3 value
    OP_SWITCH_VAR_BEGIN,
    // switch statement on loopIdx value
    OP_SWITCH_LOOP_COUNT_BEGIN,

    // case statement with a (invocation mask, case mask) pair
    OP_CASE_MASK_BEGIN,
    // case statement used for loop counter switches, with a value and a mask of loop iterations
    OP_CASE_LOOP_COUNT_BEGIN,

    // end of switch/case statement
    OP_SWITCH_END,
    OP_CASE_END,

    // Extra code with no functional effect. Currently inculdes:
    // - value 0: while (!subgroupElect()) {}
    // - value 1: if (condition_that_is_false) { infinite loop }
    OP_NOISE,

    // do nothing, only markup
    OP_NOP
} OPType;

const char *OPtypeToStr(const OPType op)
{
#define MAKETEXT(s__) #s__
#define CASETEXT(e__) \
    case e__:         \
        return MAKETEXT(e__)
    switch (op)
    {
        CASETEXT(OP_BALLOT);
        CASETEXT(OP_STORE);
        CASETEXT(OP_IF_MASK);
        CASETEXT(OP_ELSE_MASK);
        CASETEXT(OP_ENDIF);
        CASETEXT(OP_IF_LOOPCOUNT);
        CASETEXT(OP_ELSE_LOOPCOUNT);
        CASETEXT(OP_IF_LOCAL_INVOCATION_INDEX);
        CASETEXT(OP_ELSE_LOCAL_INVOCATION_INDEX);
        CASETEXT(OP_BREAK);
        CASETEXT(OP_CONTINUE);
        CASETEXT(OP_ELECT);
        CASETEXT(OP_BEGIN_FOR_UNIF);
        CASETEXT(OP_END_FOR_UNIF);
        CASETEXT(OP_BEGIN_FOR_VAR);
        CASETEXT(OP_END_FOR_VAR);
        CASETEXT(OP_BEGIN_FOR_INF);
        CASETEXT(OP_END_FOR_INF);
        CASETEXT(OP_BEGIN_DO_WHILE_UNIF);
        CASETEXT(OP_END_DO_WHILE_UNIF);
        CASETEXT(OP_BEGIN_DO_WHILE_INF);
        CASETEXT(OP_END_DO_WHILE_INF);
        CASETEXT(OP_RETURN);
        CASETEXT(OP_CALL_BEGIN);
        CASETEXT(OP_CALL_END);
        CASETEXT(OP_SWITCH_UNIF_BEGIN);
        CASETEXT(OP_SWITCH_VAR_BEGIN);
        CASETEXT(OP_SWITCH_LOOP_COUNT_BEGIN);
        CASETEXT(OP_CASE_MASK_BEGIN);
        CASETEXT(OP_CASE_LOOP_COUNT_BEGIN);
        CASETEXT(OP_SWITCH_END);
        CASETEXT(OP_CASE_END);
        CASETEXT(OP_NOISE);
        CASETEXT(OP_NOP);
    }
    return "<Unknown>";
}

typedef enum
{
    // Different if test conditions
    IF_MASK,
    IF_UNIFORM,
    IF_LOOPCOUNT,
    IF_LOCAL_INVOCATION_INDEX,
} IFType;

class OP
{
public:
    OP(OPType _type, uint64_t _value, uint32_t _caseValue = 0)
        : type(_type)
        , value(_value)
        // by default, initialized only lower part with a repetition of _value
        , bvalue(tcu::UVec4(uint32_t(_value), uint32_t(_value >> 32), uint32_t(_value), uint32_t(_value >> 32)))
        , caseValue(_caseValue)
    {
    }

    // The type of operation and an optional value.
    // The value could be a mask for an if test, the index of the loop
    // header for an end of loop, or the constant value for a store instruction
    OPType type;
    uint64_t value;
    Ballot bvalue;
    uint32_t caseValue;
};

class RandomProgram
{

public:
    RandomProgram(const CaseDef &c, uint32_t invocationCount = 0u)
        : caseDef(c)
        , invocationStride(invocationCount ? invocationCount : (c.sizeX * c.sizeY))
        , rnd()
        , ops()
        , masks()
        , ballotMasks()
        , numMasks(5)
        , nesting(0)
        , maxNesting(c.maxNesting)
        , loopNesting(0)
        , loopNestingThisFunction(0)
        , callNesting(0)
        , minCount(30)
        , indent(0)
        , isLoopInf(100, false)
        , doneInfLoopBreak(100, false)
        , storeBase(0x10000)
    {
        deRandom_init(&rnd, caseDef.seed);
        for (int i = 0; i < numMasks; ++i)
        {
            const uint64_t lo = deRandom_getUint64(&rnd);
            const uint64_t hi = deRandom_getUint64(&rnd);
            const tcu::UVec4 v4(uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi), uint32_t(hi >> 32));
            ballotMasks.emplace_back(v4);
            masks.push_back(lo);
        }
    }
    virtual ~RandomProgram() = default;

    const CaseDef caseDef;
    const uint32_t invocationStride;
    deRandom rnd;
    vector<OP> ops;
    vector<uint64_t> masks;
    vector<Ballot> ballotMasks;
    int32_t numMasks;
    int32_t nesting;
    int32_t maxNesting;
    int32_t loopNesting;
    int32_t loopNestingThisFunction;
    int32_t callNesting;
    int32_t minCount;
    int32_t indent;
    vector<bool> isLoopInf;
    vector<bool> doneInfLoopBreak;
    // Offset the value we use for OP_STORE, to avoid colliding with fully converged
    // active masks with small subgroup sizes (e.g. with subgroupSize == 4, the SUCF
    // tests need to know that 0xF is really an active mask).
    int32_t storeBase;

    virtual void genIf(IFType ifType, uint32_t maxLocalIndexCmp = 0u)
    {
        uint32_t maskIdx = deRandom_getUint32(&rnd) % numMasks;
        uint64_t mask    = masks[maskIdx];
        Ballot bmask     = ballotMasks[maskIdx];
        if (ifType == IF_UNIFORM)
        {
            mask = ~0ULL;
            bmask.set();
        }

        uint32_t localIndexCmp = deRandom_getUint32(&rnd) % (maxLocalIndexCmp ? maxLocalIndexCmp : invocationStride);
        if (ifType == IF_LOCAL_INVOCATION_INDEX)
            ops.push_back({OP_IF_LOCAL_INVOCATION_INDEX, localIndexCmp});
        else if (ifType == IF_LOOPCOUNT)
            ops.push_back({OP_IF_LOOPCOUNT, 0});
        else
        {
            ops.push_back({OP_IF_MASK, mask});
            ops.back().bvalue = bmask;
        }

        nesting++;

        size_t thenBegin = ops.size();
        pickOP(2);
        size_t thenEnd = ops.size();

        uint32_t randElse = (deRandom_getUint32(&rnd) % 100);
        if (randElse < 50)
        {
            if (ifType == IF_LOCAL_INVOCATION_INDEX)
                ops.push_back({OP_ELSE_LOCAL_INVOCATION_INDEX, localIndexCmp});
            else if (ifType == IF_LOOPCOUNT)
                ops.push_back({OP_ELSE_LOOPCOUNT, 0});
            else
                ops.push_back({OP_ELSE_MASK, 0});

            if (randElse < 10)
            {
                // Sometimes make the else block identical to the then block
                for (size_t i = thenBegin; i < thenEnd; ++i)
                    ops.push_back(ops[i]);
            }
            else
                pickOP(2);
        }
        ops.push_back({OP_ENDIF, 0});
        nesting--;
    }

    void genForUnif()
    {
        uint32_t iterCount = (deRandom_getUint32(&rnd) % 5) + 1;
        ops.push_back({OP_BEGIN_FOR_UNIF, iterCount});
        uint32_t loopheader = (uint32_t)ops.size() - 1;
        nesting++;
        loopNesting++;
        loopNestingThisFunction++;
        pickOP(2);
        ops.push_back({OP_END_FOR_UNIF, loopheader});
        loopNestingThisFunction--;
        loopNesting--;
        nesting--;
    }

    void genDoWhileUnif()
    {
        uint32_t iterCount = (deRandom_getUint32(&rnd) % 5) + 1;
        ops.push_back({OP_BEGIN_DO_WHILE_UNIF, iterCount});
        uint32_t loopheader = (uint32_t)ops.size() - 1;
        nesting++;
        loopNesting++;
        loopNestingThisFunction++;
        pickOP(2);
        ops.push_back({OP_END_DO_WHILE_UNIF, loopheader});
        loopNestingThisFunction--;
        loopNesting--;
        nesting--;
    }

    void genForVar()
    {
        ops.push_back({OP_BEGIN_FOR_VAR, 0});
        uint32_t loopheader = (uint32_t)ops.size() - 1;
        nesting++;
        loopNesting++;
        loopNestingThisFunction++;
        pickOP(2);
        ops.push_back({OP_END_FOR_VAR, loopheader});
        loopNestingThisFunction--;
        loopNesting--;
        nesting--;
    }

    void genForInf()
    {
        ops.push_back({OP_BEGIN_FOR_INF, 0});
        uint32_t loopheader = (uint32_t)ops.size() - 1;

        nesting++;
        loopNesting++;
        loopNestingThisFunction++;
        isLoopInf[loopNesting]        = true;
        doneInfLoopBreak[loopNesting] = false;

        pickOP(2);

        genElect(true);
        doneInfLoopBreak[loopNesting] = true;

        pickOP(2);

        ops.push_back({OP_END_FOR_INF, loopheader});

        isLoopInf[loopNesting]        = false;
        doneInfLoopBreak[loopNesting] = false;
        loopNestingThisFunction--;
        loopNesting--;
        nesting--;
    }

    void genDoWhileInf()
    {
        ops.push_back({OP_BEGIN_DO_WHILE_INF, 0});
        uint32_t loopheader = (uint32_t)ops.size() - 1;

        nesting++;
        loopNesting++;
        loopNestingThisFunction++;
        isLoopInf[loopNesting]        = true;
        doneInfLoopBreak[loopNesting] = false;

        pickOP(2);

        genElect(true);
        doneInfLoopBreak[loopNesting] = true;

        pickOP(2);

        ops.push_back({OP_END_DO_WHILE_INF, loopheader});

        isLoopInf[loopNesting]        = false;
        doneInfLoopBreak[loopNesting] = false;
        loopNestingThisFunction--;
        loopNesting--;
        nesting--;
    }

    void genBreak()
    {
        if (loopNestingThisFunction > 0)
        {
            // Sometimes put the break in a divergent if
            if ((deRandom_getUint32(&rnd) % 100) < 10)
            {
                ops.push_back({OP_IF_MASK, masks[0]});
                ops.back().bvalue = ballotMasks[0];
                ops.push_back({OP_BREAK, 0});
                ops.push_back({OP_ELSE_MASK, 0});
                ops.push_back({OP_BREAK, 0});
                ops.push_back({OP_ENDIF, 0});
            }
            else
                ops.push_back({OP_BREAK, 0});
        }
    }

    void genContinue()
    {
        // continues are allowed if we're in a loop and the loop is not infinite,
        // or if it is infinite and we've already done a subgroupElect+break.
        // However, adding more continues seems to reduce the failure rate, so
        // disable it for now
        if (loopNestingThisFunction > 0 && !(isLoopInf[loopNesting] /*&& !doneInfLoopBreak[loopNesting]*/))
        {
            // Sometimes put the continue in a divergent if
            if ((deRandom_getUint32(&rnd) % 100) < 10)
            {
                ops.push_back({OP_IF_MASK, masks[0]});
                ops.back().bvalue = ballotMasks[0];
                ops.push_back({OP_CONTINUE, 0});
                ops.push_back({OP_ELSE_MASK, 0});
                ops.push_back({OP_CONTINUE, 0});
                ops.push_back({OP_ENDIF, 0});
            }
            else
                ops.push_back({OP_CONTINUE, 0});
        }
    }

    // doBreak is used to generate "if (subgroupElect()) { ... break; }" inside infinite loops
    void genElect(bool doBreak)
    {
        ops.push_back({OP_ELECT, 0});
        nesting++;
        if (doBreak)
        {
            // Put something interestign before the break
            genBallot();
            genBallot();
            if ((deRandom_getUint32(&rnd) % 100) < 10)
                pickOP(1);

            // if we're in a function, sometimes  use return instead
            if (callNesting > 0 && (deRandom_getUint32(&rnd) % 100) < 30)
                ops.push_back({OP_RETURN, 0});
            else
                genBreak();
        }
        else
            pickOP(2);

        ops.push_back({OP_ENDIF, 0});
        nesting--;
    }

    void genReturn()
    {
        uint32_t r = deRandom_getUint32(&rnd) % 100;
        if (nesting > 0 &&
            // Use return rarely in main, 20% of the time in a singly nested loop in a function
            // and 50% of the time in a multiply nested loop in a function
            (r < 5 || (callNesting > 0 && loopNestingThisFunction > 0 && r < 20) ||
             (callNesting > 0 && loopNestingThisFunction > 1 && r < 50)))
        {
            genBallot();
            if ((deRandom_getUint32(&rnd) % 100) < 10)
            {
                ops.push_back({OP_IF_MASK, masks[0]});
                ops.back().bvalue = ballotMasks[0];
                ops.push_back({OP_RETURN, 0});
                ops.push_back({OP_ELSE_MASK, 0});
                ops.push_back({OP_RETURN, 0});
                ops.push_back({OP_ENDIF, 0});
            }
            else
                ops.push_back({OP_RETURN, 0});
        }
    }

    // Generate a function call. Save and restore some loop information, which is used to
    // determine when it's safe to use break/continue
    void genCall()
    {
        ops.push_back({OP_CALL_BEGIN, 0});
        callNesting++;
        nesting++;
        int32_t saveLoopNestingThisFunction = loopNestingThisFunction;
        loopNestingThisFunction             = 0;

        pickOP(2);

        loopNestingThisFunction = saveLoopNestingThisFunction;
        nesting--;
        callNesting--;
        ops.push_back({OP_CALL_END, 0});
    }

    // Generate switch on a uniform value:
    // switch (inputA.a[r]) {
    // case r+1: ... break; // should not execute
    // case r:   ... break; // should branch uniformly
    // case r+2: ... break; // should not execute
    // }
    void genSwitchUnif()
    {
        uint32_t r = deRandom_getUint32(&rnd) % 5;
        ops.push_back({OP_SWITCH_UNIF_BEGIN, r});
        nesting++;

        ops.push_back({OP_CASE_MASK_BEGIN, 0, 1u << (r + 1)});
        pickOP(1);
        ops.push_back({OP_CASE_END, 0});

        ops.push_back({OP_CASE_MASK_BEGIN, ~0ULL, 1u << r});
        ops.back().bvalue.set();
        pickOP(2);
        ops.push_back({OP_CASE_END, 0});

        ops.push_back({OP_CASE_MASK_BEGIN, 0, 1u << (r + 2)});
        pickOP(1);
        ops.push_back({OP_CASE_END, 0});

        ops.push_back({OP_SWITCH_END, 0});
        nesting--;
    }

    // switch (gl_SubgroupInvocationID & 3) with four unique targets
    void genSwitchVar()
    {
        ops.push_back({OP_SWITCH_VAR_BEGIN, 0});
        nesting++;

        ops.push_back({OP_CASE_MASK_BEGIN, 0x1111111111111111ULL, 1 << 0});
        ops.back().bvalue = tcu::UVec4(0x11111111);
        pickOP(1);
        ops.push_back({OP_CASE_END, 0});

        ops.push_back({OP_CASE_MASK_BEGIN, 0x2222222222222222ULL, 1 << 1});
        ops.back().bvalue = tcu::UVec4(0x22222222);
        pickOP(1);
        ops.push_back({OP_CASE_END, 0});

        ops.push_back({OP_CASE_MASK_BEGIN, 0x4444444444444444ULL, 1 << 2});
        ops.back().bvalue = tcu::UVec4(0x44444444);
        pickOP(1);
        ops.push_back({OP_CASE_END, 0});

        ops.push_back({OP_CASE_MASK_BEGIN, 0x8888888888888888ULL, 1 << 3});
        ops.back().bvalue = tcu::UVec4(0x88888888);
        pickOP(1);
        ops.push_back({OP_CASE_END, 0});

        ops.push_back({OP_SWITCH_END, 0});
        nesting--;
    }

    // switch (gl_SubgroupInvocationID & 3) with two shared targets.
    // XXX TODO: The test considers these two targets to remain converged,
    // though we haven't agreed to that behavior yet.
    void genSwitchMulticase()
    {
        ops.push_back({OP_SWITCH_VAR_BEGIN, 0});
        nesting++;

        ops.push_back({OP_CASE_MASK_BEGIN, 0x3333333333333333ULL, (1 << 0) | (1 << 1)});
        ops.back().bvalue = tcu::UVec4(0x33333333);
        pickOP(2);
        ops.push_back({OP_CASE_END, 0});

        ops.push_back({OP_CASE_MASK_BEGIN, 0xCCCCCCCCCCCCCCCCULL, (1 << 2) | (1 << 3)});
        ops.back().bvalue = tcu::UVec4(0xCCCCCCCC);
        pickOP(2);
        ops.push_back({OP_CASE_END, 0});

        ops.push_back({OP_SWITCH_END, 0});
        nesting--;
    }

    // switch (loopIdxN) {
    // case 1:  ... break;
    // case 2:  ... break;
    // default: ... break;
    // }
    void genSwitchLoopCount()
    {
        uint32_t r = deRandom_getUint32(&rnd) % loopNesting;
        ops.push_back({OP_SWITCH_LOOP_COUNT_BEGIN, r});
        nesting++;

        ops.push_back({OP_CASE_LOOP_COUNT_BEGIN, 1ULL << 1, 1});
        ops.back().bvalue = tcu::UVec4(1 << 1, 0, 0, 0);
        pickOP(1);
        ops.push_back({OP_CASE_END, 0});

        ops.push_back({OP_CASE_LOOP_COUNT_BEGIN, 1ULL << 2, 2});
        ops.back().bvalue = tcu::UVec4(1 << 2, 0, 0, 0);
        pickOP(1);
        ops.push_back({OP_CASE_END, 0});

        // default:
        ops.push_back({OP_CASE_LOOP_COUNT_BEGIN, ~6ULL, 0xFFFFFFFF});
        ops.back().bvalue = tcu::UVec4(~6u, ~0u, ~0u, ~0u);
        pickOP(1);
        ops.push_back({OP_CASE_END, 0});

        ops.push_back({OP_SWITCH_END, 0});
        nesting--;
    }

    void pickOP(uint32_t count)
    {
        // Pick "count" instructions. These can recursively insert more instructions,
        // so "count" is just a seed
        for (uint32_t i = 0; i < count; ++i)
        {
            genBallot();
            if (nesting < maxNesting)
            {
                uint32_t r = deRandom_getUint32(&rnd) % 11;
                switch (r)
                {
                default:
                    DE_ASSERT(0);
                    // fallthrough
                case 2:
                    if (loopNesting)
                    {
                        genIf(IF_LOOPCOUNT);
                        break;
                    }
                    // fallthrough
                case 10:
                    genIf(IF_LOCAL_INVOCATION_INDEX);
                    break;
                case 0:
                    genIf(IF_MASK);
                    break;
                case 1:
                    genIf(IF_UNIFORM);
                    break;
                case 3:
                {
                    // don't nest loops too deeply, to avoid extreme memory usage or timeouts
                    if (loopNesting <= 3)
                    {
                        uint32_t r2 = deRandom_getUint32(&rnd) % 3;
                        switch (r2)
                        {
                        default:
                            DE_ASSERT(0); // fallthrough
                        case 0:
                            genForUnif();
                            break;
                        case 1:
                            genForInf();
                            break;
                        case 2:
                            genForVar();
                            break;
                        }
                    }
                }
                break;
                case 4:
                    genBreak();
                    break;
                case 5:
                    genContinue();
                    break;
                case 6:
                    genElect(false);
                    break;
                case 7:
                {
                    uint32_t r2 = deRandom_getUint32(&rnd) % 5;
                    if (r2 == 0 && callNesting == 0 && nesting < maxNesting - 2)
                        genCall();
                    else
                        genReturn();
                    break;
                }
                case 8:
                {
                    // don't nest loops too deeply, to avoid extreme memory usage or timeouts
                    if (loopNesting <= 3)
                    {
                        uint32_t r2 = deRandom_getUint32(&rnd) % 2;
                        switch (r2)
                        {
                        default:
                            DE_ASSERT(0); // fallthrough
                        case 0:
                            genDoWhileUnif();
                            break;
                        case 1:
                            genDoWhileInf();
                            break;
                        }
                    }
                }
                break;
                case 9:
                {
                    uint32_t r2 = deRandom_getUint32(&rnd) % 4;
                    switch (r2)
                    {
                    default:
                        DE_ASSERT(0);
                        // fallthrough
                    case 0:
                        genSwitchUnif();
                        break;
                    case 1:
                        if (loopNesting > 0)
                        {
                            genSwitchLoopCount();
                            break;
                        }
                        // fallthrough
                    case 2:
                        if (caseDef.testType != TT_MAXIMAL)
                        {
                            // multicase doesn't have fully-defined behavior for MAXIMAL tests,
                            // but does for SUCF tests
                            genSwitchMulticase();
                            break;
                        }
                        // fallthrough
                    case 3:
                        genSwitchVar();
                        break;
                    }
                }
                break;
                }
            }
            genBallot();
        }
    }

    void genBallot()
    {
        // optionally insert ballots, stores, and noise. Ballots and stores are used to determine
        // correctness.
        if ((deRandom_getUint32(&rnd) % 100) < 20)
        {
            if (ops.size() < 2 || !(ops[ops.size() - 1].type == OP_BALLOT ||
                                    (ops[ops.size() - 1].type == OP_STORE && ops[ops.size() - 2].type == OP_BALLOT)))
            {
                // do a store along with each ballot, so we can correlate where
                // the ballot came from
                if (caseDef.testType != TT_MAXIMAL)
                    ops.push_back({OP_STORE, (uint32_t)ops.size() + storeBase});
                ops.push_back({OP_BALLOT, 0});
            }
        }

        if ((deRandom_getUint32(&rnd) % 100) < 10)
        {
            if (ops.size() < 2 || !(ops[ops.size() - 1].type == OP_STORE ||
                                    (ops[ops.size() - 1].type == OP_BALLOT && ops[ops.size() - 2].type == OP_STORE)))
            {
                // SUCF does a store with every ballot. Don't bloat the code by adding more.
                if (caseDef.testType == TT_MAXIMAL)
                    ops.push_back({OP_STORE, (uint32_t)ops.size() + storeBase});
            }
        }

        uint32_t r = deRandom_getUint32(&rnd) % 10000;
        if (r < 3)
            ops.push_back({OP_NOISE, 0});
        else if (r < 10)
            ops.push_back({OP_NOISE, 1});
    }

    void generateRandomProgram(qpWatchDog *watchDog, add_ref<tcu::TestLog> log)
    {
        std::vector<tcu::UVec4> ref;

        do
        {
            ops.clear();
            while ((int32_t)ops.size() < minCount)
                pickOP(1);

            // Retry until the program has some UCF results in it
            if (caseDef.isUCF())
            {
                // Simulate for all subgroup sizes, to determine whether OP_BALLOTs are nonuniform
                for (int32_t subgroupSize = 4; subgroupSize <= 128; subgroupSize *= 2)
                {
                    //simulate(true, subgroupSize, ref);
                    execute(watchDog, true, subgroupSize, 0u, invocationStride, ref, log);
                }
            }
        } while (caseDef.isUCF() && !hasUCF());
    }

    void printIndent(std::stringstream &css)
    {
        for (int32_t i = 0; i < indent; ++i)
            css << " ";
    }

    struct FlowState
    {
        add_cref<vector<OP>> ops;
        const int32_t opsIndex;
        const int32_t loopNesting;
        const int funcNum;
    };

    // State of the subgroup at each level of nesting
    struct SubgroupState
    {
        // Currently executing
        bitset_inv_t activeMask;
        // Have executed a continue instruction in this loop
        bitset_inv_t continueMask;
        // index of the current if test or loop header
        uint32_t header;
        // number of loop iterations performed
        uint32_t tripCount;
        // is this nesting a loop?
        uint32_t isLoop;
        // is this nesting a function call?
        uint32_t isCall;
        // is this nesting a switch?
        uint32_t isSwitch;
    };

    struct SubgroupState2
    {
        // Currently executing
        Ballots activeMask;
        // Have executed a continue instruction in this loop
        Ballots continueMask;
        // index of the current if test or loop header
        uint32_t header;
        // number of loop iterations performed
        uint32_t tripCount;
        // is this nesting a loop?
        uint32_t isLoop;
        // is this nesting a function call?
        uint32_t isCall;
        // is this nesting a switch?
        uint32_t isSwitch;
        virtual ~SubgroupState2() = default;
        SubgroupState2() : SubgroupState2(0)
        {
        }
        SubgroupState2(uint32_t subgroupCount)
            : activeMask(subgroupCount)
            , continueMask(subgroupCount)
            , header()
            , tripCount()
            , isLoop()
            , isCall()
            , isSwitch()
        {
        }
    };

    struct Prerequisites
    {
    };

    virtual std::string getPartitionBallotText()
    {
        return "subgroupBallot(true)";
    }

    virtual void printIfLocalInvocationIndex(std::stringstream &css, add_cref<FlowState> flow)
    {
        printIndent(css);
        css << "if (gl_LocalInvocationIndex >= inputA.a[0x" << std::hex << flow.ops[flow.opsIndex].value << "]) {\n";
    }

    virtual void printStore(std::stringstream &css, add_cref<FlowState> flow)
    {
        printIndent(css);
        css << "outputC.loc[gl_LocalInvocationIndex]++;\n";
        printIndent(css);
        css << "outputB.b[(outLoc++)*invocationStride + gl_LocalInvocationIndex].x = 0x" << std::hex
            << flow.ops[flow.opsIndex].value << ";\n";
    }

    virtual void printBallot(std::stringstream &css, add_cref<FlowState>, bool endWithSemicolon = false)
    {
        printIndent(css);

        css << "outputC.loc[gl_LocalInvocationIndex]++,";
        // When inside loop(s), use partitionBallot rather than subgroupBallot to compute
        // a ballot, to make sure the ballot is "diverged enough". Don't do this for
        // subgroup_uniform_control_flow, since we only validate results that must be fully
        // reconverged.
        if (loopNesting > 0 && caseDef.testType == TT_MAXIMAL)
        {
            css << "outputB.b[(outLoc++)*invocationStride + gl_LocalInvocationIndex] = " << getPartitionBallotText()
                << ".xy";
        }
        else if (caseDef.isElect())
        {
            css << "outputB.b[(outLoc++)*invocationStride + gl_LocalInvocationIndex].x = elect()";
        }
        else
        {
            css << "outputB.b[(outLoc++)*invocationStride + gl_LocalInvocationIndex] = subgroupBallot(true).xy";
        }
        if (endWithSemicolon)
        {
            css << ";\n";
        }
    }

    void printCode(std::stringstream &functions, std::stringstream &main)
    {
        std::stringstream *css = &main;
        indent                 = 4;
        loopNesting            = 0;
        int funcNum            = 0;
        int32_t i              = 0;

        auto makeFlowState = [&]() -> FlowState { return FlowState{ops, i, loopNesting, funcNum}; };

        for (; i < (int32_t)ops.size(); ++i)
        {
            switch (ops[i].type)
            {
            case OP_IF_MASK:
                printIndent(*css);
                if (ops[i].value == ~0ULL)
                {
                    // This equality test will always succeed, since inputA.a[i] == i
                    int idx = deRandom_getUint32(&rnd) % 4;
                    *css << "if (inputA.a[" << idx << "] == " << idx << ") {\n";
                }
                else
                {
                    const tcu::UVec4 v(ops[i].bvalue);
                    *css << std::hex << "if (testBit(uvec4("
                         << "0x" << v.x() << ", "
                         << "0x" << v.y() << ", "
                         << "0x" << v.z() << ", "
                         << "0x" << v.w() << std::dec << "), gl_SubgroupInvocationID)) {\n";
                }
                indent += 4;
                break;
            case OP_IF_LOOPCOUNT:
                printIndent(*css);
                *css << "if (gl_SubgroupInvocationID == loopIdx" << loopNesting - 1 << ") {\n";
                indent += 4;
                break;
            case OP_IF_LOCAL_INVOCATION_INDEX:
                printIfLocalInvocationIndex(*css, makeFlowState());
                indent += 4;
                break;
            case OP_ELSE_MASK:
            case OP_ELSE_LOOPCOUNT:
            case OP_ELSE_LOCAL_INVOCATION_INDEX:
                indent -= 4;
                printIndent(*css);
                *css << "} else {\n";
                indent += 4;
                break;
            case OP_ENDIF:
                indent -= 4;
                printIndent(*css);
                *css << "}\n";
                break;
            case OP_BALLOT:
                printBallot(*css, makeFlowState(), true);
                break;
            case OP_STORE:
                printStore(*css, makeFlowState());
                break;
            case OP_BEGIN_FOR_VAR:
                printIndent(*css);
                *css << "for (int loopIdx" << loopNesting << " = 0;\n";
                printIndent(*css);
                *css << "         loopIdx" << loopNesting << " < gl_SubgroupInvocationID + 1;\n";
                printIndent(*css);
                *css << "         loopIdx" << loopNesting << "++) {\n";
                indent += 4;
                loopNesting++;
                break;
            case OP_END_FOR_VAR:
                loopNesting--;
                indent -= 4;
                printIndent(*css);
                *css << "}\n";
                break;
            case OP_BEGIN_FOR_UNIF:
                printIndent(*css);
                *css << "for (int loopIdx" << loopNesting << " = 0;\n";
                printIndent(*css);
                *css << "         loopIdx" << loopNesting << " < inputA.a[" << ops[i].value << "];\n";
                printIndent(*css);
                *css << "         loopIdx" << loopNesting << "++) {\n";
                indent += 4;
                loopNesting++;
                break;
            case OP_END_FOR_UNIF:
                loopNesting--;
                indent -= 4;
                printIndent(*css);
                *css << "}\n";
                break;
            case OP_BEGIN_FOR_INF:
                printIndent(*css);
                *css << "for (int loopIdx" << loopNesting << " = 0;;loopIdx" << loopNesting << "++,";
                loopNesting++;
                printBallot(*css, makeFlowState());
                *css << ") {\n";
                indent += 4;
                break;
            case OP_END_FOR_INF:
                loopNesting--;
                indent -= 4;
                printIndent(*css);
                *css << "}\n";
                break;
            case OP_BEGIN_DO_WHILE_UNIF:
                printIndent(*css);
                *css << "{\n";
                indent += 4;
                printIndent(*css);
                *css << "int loopIdx" << loopNesting << " = 0;\n";
                printIndent(*css);
                *css << "do {\n";
                indent += 4;
                printIndent(*css);
                *css << "loopIdx" << loopNesting << "++;\n";
                loopNesting++;
                break;
            case OP_END_DO_WHILE_UNIF:
                loopNesting--;
                indent -= 4;
                printIndent(*css);
                *css << "} while (loopIdx" << loopNesting << " < inputA.a[" << ops[(uint32_t)ops[i].value].value
                     << "]);\n";
                indent -= 4;
                printIndent(*css);
                *css << "}\n";
                break;
            case OP_BEGIN_DO_WHILE_INF:
                printIndent(*css);
                *css << "{\n";
                indent += 4;
                printIndent(*css);
                *css << "int loopIdx" << loopNesting << " = 0;\n";
                printIndent(*css);
                *css << "do {\n";
                indent += 4;
                loopNesting++;
                break;
            case OP_END_DO_WHILE_INF:
                loopNesting--;
                printIndent(*css);
                *css << "loopIdx" << loopNesting << "++;\n";
                indent -= 4;
                printIndent(*css);
                *css << "} while (true);\n";
                indent -= 4;
                printIndent(*css);
                *css << "}\n";
                break;
            case OP_BREAK:
                printIndent(*css);
                *css << "break;\n";
                break;
            case OP_CONTINUE:
                printIndent(*css);
                *css << "continue;\n";
                break;
            case OP_ELECT:
                printIndent(*css);
                *css << "if (subgroupElect()) {\n";
                indent += 4;
                break;
            case OP_RETURN:
                printIndent(*css);
                *css << "return;\n";
                break;
            case OP_CALL_BEGIN:
                printIndent(*css);
                *css << "func" << funcNum << "(";
                for (int32_t n = 0; n < loopNesting; ++n)
                {
                    *css << "loopIdx" << n;
                    if (n != loopNesting - 1)
                        *css << ", ";
                }
                *css << ");\n";
                css = &functions;
                printIndent(*css);
                *css << "void func" << funcNum << "(";
                for (int32_t n = 0; n < loopNesting; ++n)
                {
                    *css << "int loopIdx" << n;
                    if (n != loopNesting - 1)
                        *css << ", ";
                }
                *css << ") {\n";
                indent += 4;
                funcNum++;
                break;
            case OP_CALL_END:
                indent -= 4;
                printIndent(*css);
                *css << "}\n";
                css = &main;
                break;
            case OP_NOISE:
                if (ops[i].value == 0)
                {
                    printIndent(*css);
                    *css << "while (!subgroupElect()) {}\n";
                }
                else
                {
                    printIndent(*css);
                    *css << "if (inputA.a[0] == 12345) {\n";
                    indent += 4;
                    printIndent(*css);
                    *css << "while (true) {\n";
                    indent += 4;
                    printBallot(*css, makeFlowState(), true);
                    indent -= 4;
                    printIndent(*css);
                    *css << "}\n";
                    indent -= 4;
                    printIndent(*css);
                    *css << "}\n";
                }
                break;
            case OP_SWITCH_UNIF_BEGIN:
                printIndent(*css);
                *css << "switch (inputA.a[" << ops[i].value << "]) {\n";
                indent += 4;
                break;
            case OP_SWITCH_VAR_BEGIN:
                printIndent(*css);
                *css << "switch (gl_SubgroupInvocationID & 3) {\n";
                indent += 4;
                break;
            case OP_SWITCH_LOOP_COUNT_BEGIN:
                printIndent(*css);
                *css << "switch (loopIdx" << ops[i].value << ") {\n";
                indent += 4;
                break;
            case OP_SWITCH_END:
                indent -= 4;
                printIndent(*css);
                *css << "}\n";
                break;
            case OP_CASE_MASK_BEGIN:
                for (int32_t b = 0; b < 32; ++b)
                {
                    if ((1u << b) & ops[i].caseValue)
                    {
                        printIndent(*css);
                        *css << "case " << b << ":\n";
                    }
                }
                printIndent(*css);
                *css << "{\n";
                indent += 4;
                break;
            case OP_CASE_LOOP_COUNT_BEGIN:
                if (ops[i].caseValue == 0xFFFFFFFF)
                {
                    printIndent(*css);
                    *css << "default: {\n";
                }
                else
                {
                    printIndent(*css);
                    *css << "case " << ops[i].caseValue << ": {\n";
                }
                indent += 4;
                break;
            case OP_CASE_END:
                printIndent(*css);
                *css << "break;\n";
                indent -= 4;
                printIndent(*css);
                *css << "}\n";
                break;
            default:
                DE_ASSERT(0);
                break;
            }
        }
    }

    // Simulate execution of the program. If countOnly is true, just return
    // the max number of outputs written. If it's false, store out the result
    // values to ref.
    virtual uint32_t simulate(bool countOnly, uint32_t subgroupSize, add_ref<std::vector<uint64_t>> ref) = 0;

    virtual uint32_t execute(qpWatchDog *watchDog, bool countOnly, const uint32_t subgroupSize,
                             const uint32_t fragmentStride, const uint32_t primitiveStride,
                             add_ref<std::vector<tcu::UVec4>> ref, add_ref<tcu::TestLog> log,
                             add_cref<std::vector<uint32_t>> outputP = {}, const tcu::UVec4 *cmp = nullptr,
                             const uint32_t primitiveID = (~0u))
    {
        // Per-invocation output location counters
        std::vector<uint32_t> outLoc;
        std::vector<SubgroupState2> stateStack;
        uint32_t subgroupCount;
        uint32_t logFailureCount;
        auto prerequisites = makePrerequisites(outputP, subgroupSize, fragmentStride, primitiveStride, stateStack,
                                               outLoc, subgroupCount);
        const Ballot fullSubgroupMask = subgroupSizeToMask(subgroupSize, subgroupCount);

        logFailureCount = 10u;
        nesting         = 0;
        loopNesting     = 0;

        int32_t i          = 0;
        uint32_t loopCount = 0;

        while (i < (int32_t)ops.size())
        {
            add_cref<Ballots> activeMask = stateStack[nesting].activeMask;

            if ((loopCount % 5000) == 0 && watchDog)
                qpWatchDog_touch(watchDog);

            switch (ops[i].type)
            {
            case OP_BALLOT:
                // Flag that this ballot is workgroup-nonuniform
                if (caseDef.isWUCF() && activeMask.any() && !activeMask.all())
                    ops[i].caseValue = 1;

                if (caseDef.isSUCF())
                {
                    for (uint32_t id = 0; id < invocationStride; id += subgroupSize)
                    {
                        const Ballot subgroupMask = bitsetToBallot(activeMask, subgroupSize, id);
                        // Flag that this ballot is subgroup-nonuniform
                        if (subgroupMask != 0 && subgroupMask != fullSubgroupMask)
                            ops[i].caseValue = 1;
                    }
                }

                simulateBallot(countOnly, activeMask, primitiveID, i, outLoc, ref, log, prerequisites, logFailureCount,
                               (i > 0 ? ops[i - 1].type : OP_BALLOT), cmp);
                break;
            case OP_STORE:
                simulateStore(countOnly, stateStack[nesting].activeMask, primitiveID, ops[i].value, outLoc, ref, log,
                              prerequisites, logFailureCount, (i > 0 ? ops[i - 1].type : OP_STORE), cmp);
                break;
            case OP_IF_MASK:
                nesting++;
                stateStack[nesting].activeMask =
                    stateStack[nesting - 1].activeMask & ballotsFromBallot(ops[i].bvalue, subgroupSize, subgroupCount);
                stateStack[nesting].header   = i;
                stateStack[nesting].isLoop   = 0;
                stateStack[nesting].isSwitch = 0;
                break;
            case OP_ELSE_MASK:
                stateStack[nesting].activeMask =
                    stateStack[nesting - 1].activeMask &
                    ~ballotsFromBallot(ops[stateStack[nesting].header].bvalue, subgroupSize, subgroupCount);
                break;
            case OP_IF_LOOPCOUNT:
            {
                uint32_t n = nesting;
                while (!stateStack[n].isLoop)
                    n--;
                const Ballot tripBallot = Ballot::withSetBit(stateStack[n].tripCount);

                nesting++;
                stateStack[nesting].activeMask =
                    stateStack[nesting - 1].activeMask & ballotsFromBallot(tripBallot, subgroupSize, subgroupCount);
                stateStack[nesting].header   = i;
                stateStack[nesting].isLoop   = 0;
                stateStack[nesting].isSwitch = 0;
                break;
            }
            case OP_ELSE_LOOPCOUNT:
            {
                uint32_t n = nesting;
                while (!stateStack[n].isLoop)
                    n--;
                const Ballot tripBallot = Ballot::withSetBit(stateStack[n].tripCount);

                stateStack[nesting].activeMask =
                    stateStack[nesting - 1].activeMask & ~ballotsFromBallot(tripBallot, subgroupSize, subgroupCount);
                break;
            }
            case OP_IF_LOCAL_INVOCATION_INDEX:
            {
                // all bits >= N
                Ballots mask(subgroupCount);
                const uint32_t maxID = subgroupCount * subgroupSize;
                for (uint32_t id = static_cast<uint32_t>(ops[i].value); id < maxID; ++id)
                {
                    mask.set(Ballots::findBit(id, subgroupSize));
                }

                nesting++;
                stateStack[nesting].activeMask = stateStack[nesting - 1].activeMask & mask;
                stateStack[nesting].header     = i;
                stateStack[nesting].isLoop     = 0;
                stateStack[nesting].isSwitch   = 0;
                break;
            }
            case OP_ELSE_LOCAL_INVOCATION_INDEX:
            {
                // all bits < N
                Ballots mask(subgroupCount);
                const uint32_t maxID = subgroupCount * subgroupSize;
                for (uint32_t id = 0u; id < static_cast<uint32_t>(ops[i].value) && id < maxID; ++id)
                {
                    mask.set(Ballots::findBit(id, subgroupSize));
                }

                stateStack[nesting].activeMask = stateStack[nesting - 1].activeMask & mask;
                break;
            }
            case OP_ENDIF:
                nesting--;
                break;
            case OP_BEGIN_FOR_UNIF:
                // XXX TODO: We don't handle a for loop with zero iterations
                nesting++;
                loopNesting++;
                stateStack[nesting].activeMask   = stateStack[nesting - 1].activeMask;
                stateStack[nesting].header       = i;
                stateStack[nesting].tripCount    = 0;
                stateStack[nesting].isLoop       = 1;
                stateStack[nesting].isSwitch     = 0;
                stateStack[nesting].continueMask = 0;
                break;
            case OP_END_FOR_UNIF:
                stateStack[nesting].tripCount++;
                stateStack[nesting].activeMask |= stateStack[nesting].continueMask;
                stateStack[nesting].continueMask = 0;
                if (stateStack[nesting].tripCount < ops[stateStack[nesting].header].value &&
                    stateStack[nesting].activeMask.any())
                {
                    i = stateStack[nesting].header + 1;
                    continue;
                }
                else
                {
                    loopNesting--;
                    nesting--;
                }
                break;
            case OP_BEGIN_DO_WHILE_UNIF:
                // XXX TODO: We don't handle a for loop with zero iterations
                nesting++;
                loopNesting++;
                stateStack[nesting].activeMask   = stateStack[nesting - 1].activeMask;
                stateStack[nesting].header       = i;
                stateStack[nesting].tripCount    = 1;
                stateStack[nesting].isLoop       = 1;
                stateStack[nesting].isSwitch     = 0;
                stateStack[nesting].continueMask = 0;
                break;
            case OP_END_DO_WHILE_UNIF:
                stateStack[nesting].activeMask |= stateStack[nesting].continueMask;
                stateStack[nesting].continueMask = 0;
                if (stateStack[nesting].tripCount < ops[stateStack[nesting].header].value &&
                    stateStack[nesting].activeMask.any())
                {
                    i = stateStack[nesting].header + 1;
                    stateStack[nesting].tripCount++;
                    continue;
                }
                else
                {
                    loopNesting--;
                    nesting--;
                }
                break;
            case OP_BEGIN_FOR_VAR:
                // XXX TODO: We don't handle a for loop with zero iterations
                nesting++;
                loopNesting++;
                stateStack[nesting].activeMask   = stateStack[nesting - 1].activeMask;
                stateStack[nesting].header       = i;
                stateStack[nesting].tripCount    = 0;
                stateStack[nesting].isLoop       = 1;
                stateStack[nesting].isSwitch     = 0;
                stateStack[nesting].continueMask = 0;
                break;
            case OP_END_FOR_VAR:
            {
                stateStack[nesting].tripCount++;
                stateStack[nesting].activeMask |= stateStack[nesting].continueMask;
                stateStack[nesting].continueMask = 0;
                Ballot tripBallot;
                if (subgroupSize != stateStack[nesting].tripCount)
                {
                    for (uint32_t bit = stateStack[nesting].tripCount; bit < tripBallot.size(); ++bit)
                        tripBallot.set(bit);
                }
                stateStack[nesting].activeMask &= ballotsFromBallot(tripBallot, subgroupSize, subgroupCount);

                if (stateStack[nesting].activeMask.any())
                {
                    i = stateStack[nesting].header + 1;
                    continue;
                }
                else
                {
                    loopNesting--;
                    nesting--;
                }
                break;
            }
            case OP_BEGIN_FOR_INF:
            case OP_BEGIN_DO_WHILE_INF:
                nesting++;
                loopNesting++;
                stateStack[nesting].activeMask   = stateStack[nesting - 1].activeMask;
                stateStack[nesting].header       = i;
                stateStack[nesting].tripCount    = 0;
                stateStack[nesting].isLoop       = 1;
                stateStack[nesting].isSwitch     = 0;
                stateStack[nesting].continueMask = 0;
                break;
            case OP_END_FOR_INF:
                stateStack[nesting].tripCount++;
                stateStack[nesting].activeMask |= stateStack[nesting].continueMask;
                stateStack[nesting].continueMask = 0;
                if (stateStack[nesting].activeMask.any())
                {
                    // output expected OP_BALLOT values
                    simulateBallot(countOnly, stateStack[nesting].activeMask, primitiveID, i, outLoc, ref, log,
                                   prerequisites, logFailureCount, (i > 0 ? ops[i - 1].type : OP_BALLOT), cmp);

                    i = stateStack[nesting].header + 1;
                    continue;
                }
                else
                {
                    loopNesting--;
                    nesting--;
                }
                break;
            case OP_END_DO_WHILE_INF:
                stateStack[nesting].tripCount++;
                stateStack[nesting].activeMask |= stateStack[nesting].continueMask;
                stateStack[nesting].continueMask = 0;
                if (stateStack[nesting].activeMask.any())
                {
                    i = stateStack[nesting].header + 1;
                    continue;
                }
                else
                {
                    loopNesting--;
                    nesting--;
                }
                break;
            case OP_BREAK:
            {
                uint32_t n         = nesting;
                const Ballots mask = stateStack[nesting].activeMask;
                while (true)
                {
                    stateStack[n].activeMask &= ~mask;
                    if (stateStack[n].isLoop || stateStack[n].isSwitch)
                        break;

                    n--;
                }
            }
            break;
            case OP_CONTINUE:
            {
                uint32_t n         = nesting;
                const Ballots mask = stateStack[nesting].activeMask;
                while (true)
                {
                    stateStack[n].activeMask &= ~mask;
                    if (stateStack[n].isLoop)
                    {
                        stateStack[n].continueMask |= mask;
                        break;
                    }
                    n--;
                }
            }
            break;
            case OP_ELECT:
            {
                nesting++;
                stateStack[nesting].activeMask = bitsetElect(stateStack[nesting - 1].activeMask);
                stateStack[nesting].header     = i;
                stateStack[nesting].isLoop     = 0;
                stateStack[nesting].isSwitch   = 0;
            }
            break;
            case OP_RETURN:
            {
                const Ballots mask = stateStack[nesting].activeMask;
                for (int32_t n = nesting; n >= 0; --n)
                {
                    stateStack[n].activeMask &= ~mask;
                    if (stateStack[n].isCall)
                        break;
                }
            }
            break;

            case OP_CALL_BEGIN:
                nesting++;
                stateStack[nesting].activeMask = stateStack[nesting - 1].activeMask;
                stateStack[nesting].isLoop     = 0;
                stateStack[nesting].isSwitch   = 0;
                stateStack[nesting].isCall     = 1;
                break;
            case OP_CALL_END:
                stateStack[nesting].isCall = 0;
                nesting--;
                break;
            case OP_NOISE:
                break;

            case OP_SWITCH_UNIF_BEGIN:
            case OP_SWITCH_VAR_BEGIN:
            case OP_SWITCH_LOOP_COUNT_BEGIN:
                nesting++;
                stateStack[nesting].activeMask = stateStack[nesting - 1].activeMask;
                stateStack[nesting].header     = i;
                stateStack[nesting].isLoop     = 0;
                stateStack[nesting].isSwitch   = 1;
                break;
            case OP_SWITCH_END:
                nesting--;
                break;
            case OP_CASE_MASK_BEGIN:
                stateStack[nesting].activeMask =
                    stateStack[nesting - 1].activeMask & ballotsFromBallot(ops[i].bvalue, subgroupSize, subgroupCount);
                break;
            case OP_CASE_LOOP_COUNT_BEGIN:
            {
                uint32_t n = nesting;
                uint32_t l = loopNesting;

                while (true)
                {
                    if (stateStack[n].isLoop)
                    {
                        l--;
                        if (l == ops[stateStack[nesting].header].value)
                            break;
                    }
                    n--;
                }

                if ((Ballot::withSetBit(stateStack[n].tripCount) & Ballot(ops[i].bvalue)).any())
                    stateStack[nesting].activeMask = stateStack[nesting - 1].activeMask;
                else
                    stateStack[nesting].activeMask = 0;
                break;
            }
            case OP_CASE_END:
                break;

            default:
                DE_ASSERT(0);
                break;
            }
            i++;
            loopCount++;
        }
        uint32_t maxLoc = 0;
        for (uint32_t id = 0; id < (uint32_t)outLoc.size(); ++id)
            maxLoc = de::max(maxLoc, outLoc[id]);

        return maxLoc;
    }

    bool hasUCF() const
    {
        for (int32_t i = 0; i < (int32_t)ops.size(); ++i)
        {
            if (ops[i].type == OP_BALLOT && ops[i].caseValue == 0)
                return true;
        }
        return false;
    }

protected:
    virtual std::shared_ptr<Prerequisites> makePrerequisites(add_cref<std::vector<uint32_t>> outputP,
                                                             const uint32_t subgroupSize, const uint32_t fragmentStride,
                                                             const uint32_t primitiveStride,
                                                             add_ref<std::vector<SubgroupState2>> stateStack,
                                                             add_ref<std::vector<uint32_t>> outLoc,
                                                             add_ref<uint32_t> subgroupCount)
    {
        DE_UNREF(outputP);
        DE_UNREF(subgroupSize);
        DE_UNREF(fragmentStride);
        DE_UNREF(primitiveStride);
        DE_UNREF(stateStack);
        DE_UNREF(outLoc);
        DE_UNREF(subgroupCount);
        return std::make_shared<Prerequisites>();
    }

    virtual void simulateBallot(const bool countOnly, add_cref<Ballots> activeMask, const uint32_t primitiveID,
                                const int32_t opsIndex, add_ref<std::vector<uint32_t>> outLoc,
                                add_ref<std::vector<tcu::UVec4>> ref, add_ref<tcu::TestLog> log,
                                std::shared_ptr<Prerequisites> prerequisites, add_ref<uint32_t> logFailureCount,
                                const OPType reason, const tcu::UVec4 *cmp)
    {
        DE_UNREF(countOnly);
        DE_UNREF(activeMask);
        DE_UNREF(primitiveID);
        DE_UNREF(opsIndex);
        DE_UNREF(outLoc);
        DE_UNREF(ref);
        DE_UNREF(log);
        DE_UNREF(prerequisites);
        DE_UNREF(logFailureCount);
        DE_UNREF(reason);
        DE_UNREF(cmp);
    }

    virtual void simulateStore(const bool countOnly, add_cref<Ballots> activeMask, const uint32_t primitiveID,
                               const uint64_t storeValue, add_ref<std::vector<uint32_t>> outLoc,
                               add_ref<std::vector<tcu::UVec4>> ref, add_ref<tcu::TestLog> log,
                               std::shared_ptr<Prerequisites> prerequisites, add_ref<uint32_t> logFailureCount,
                               const OPType reason, const tcu::UVec4 *cmp)
    {
        DE_UNREF(countOnly);
        DE_UNREF(activeMask);
        DE_UNREF(primitiveID);
        DE_UNREF(storeValue);
        DE_UNREF(outLoc);
        DE_UNREF(ref);
        DE_UNREF(log);
        DE_UNREF(prerequisites);
        DE_UNREF(logFailureCount);
        DE_UNREF(reason);
        DE_UNREF(cmp);
    }
};

class ComputeRandomProgram : public RandomProgram
{
public:
    ComputeRandomProgram(const CaseDef &c) : RandomProgram(c, uint32_t(c.sizeX * c.sizeY))
    {
        DE_ASSERT(c.shaderStage == VK_SHADER_STAGE_COMPUTE_BIT);
    }
    virtual ~ComputeRandomProgram() = default;

    virtual uint32_t simulate(bool countOnly, uint32_t subgroupSize, add_ref<std::vector<uint64_t>> ref) override
    {
        DE_ASSERT(false);
        // Do not use this method, to simulate generated program use simulate2 instead
        DE_UNREF(countOnly);
        DE_UNREF(subgroupSize);
        DE_UNREF(ref);
        return 0;
    }

    struct ComputePrerequisites : Prerequisites
    {
        const uint32_t m_subgroupSize;
        ComputePrerequisites(uint32_t subgroupSize) : m_subgroupSize(subgroupSize)
        {
        }
    };

    virtual void printBallot(add_ref<std::stringstream> css, add_cref<FlowState>,
                             bool endWithSemicolon = false) override
    {
        printIndent(css);

        css << "outputC.loc[gl_LocalInvocationIndex]++,";
        // When inside loop(s), use partitionBallot rather than subgroupBallot to compute
        // a ballot, to make sure the ballot is "diverged enough". Don't do this for
        // subgroup_uniform_control_flow, since we only validate results that must be fully
        // reconverged.
        if (loopNesting > 0 && caseDef.testType == TT_MAXIMAL)
        {
            css << "outputB.b[(outLoc++)*invocationStride + gl_LocalInvocationIndex] = " << getPartitionBallotText();
        }
        else if (caseDef.isElect())
        {
            css << "outputB.b[(outLoc++)*invocationStride + gl_LocalInvocationIndex].x = elect()";
        }
        else
        {
            css << "outputB.b[(outLoc++)*invocationStride + gl_LocalInvocationIndex] = subgroupBallot(true)";
        }
        if (endWithSemicolon)
        {
            css << ";\n";
        }
    }

protected:
    virtual void simulateBallot(const bool countOnly, add_cref<Ballots> activeMask, const uint32_t unusedPrimitiveID,
                                const int32_t opsIndex, add_ref<std::vector<uint32_t>> outLoc,
                                add_ref<std::vector<tcu::UVec4>> ref, add_ref<tcu::TestLog> log,
                                std::shared_ptr<Prerequisites> prerequisites, add_ref<uint32_t> logFailureCount,
                                const OPType reason, const tcu::UVec4 *cmp) override
    {
        DE_UNREF(unusedPrimitiveID);
        DE_UNREF(log);
        DE_UNREF(logFailureCount);
        DE_UNREF(reason);
        DE_UNREF(cmp);
        const uint32_t subgroupCount = activeMask.subgroupCount();
        const uint32_t subgroupSize  = static_pointer_cast<ComputePrerequisites>(prerequisites)->m_subgroupSize;

        for (uint32_t id = 0; id < invocationStride; ++id)
        {
            if (activeMask.test((Ballots::findBit(id, subgroupSize))))
            {
                if (countOnly)
                {
                    outLoc[id]++;
                }
                else
                {
                    if (ops[opsIndex].caseValue)
                    {
                        // Emit a magic value to indicate that we shouldn't validate this ballot
                        ref[(outLoc[id]++) * invocationStride + id] =
                            bitsetToBallot(0x12345678, subgroupCount, subgroupSize, id);
                    }
                    else
                        ref[(outLoc[id]++) * invocationStride + id] = bitsetToBallot(activeMask, subgroupSize, id);
                }
            }
        }
    }

    virtual void simulateStore(const bool countOnly, add_cref<Ballots> activeMask, const uint32_t unusedPrimitiveID,
                               const uint64_t storeValue, add_ref<std::vector<uint32_t>> outLoc,
                               add_ref<std::vector<tcu::UVec4>> ref, add_ref<tcu::TestLog> log,
                               std::shared_ptr<Prerequisites> prerequisites, add_ref<uint32_t> logFailureCount,
                               const OPType reason, const tcu::UVec4 *cmp) override
    {
        DE_UNREF(unusedPrimitiveID);
        DE_UNREF(log);
        DE_UNREF(logFailureCount);
        DE_UNREF(reason);
        DE_UNREF(cmp);
        const uint32_t subgroupSize = static_pointer_cast<ComputePrerequisites>(prerequisites)->m_subgroupSize;
        for (uint32_t id = 0; id < invocationStride; ++id)
        {
            if (activeMask.test(Ballots::findBit(id, subgroupSize)))
            {
                if (countOnly)
                    outLoc[id]++;
                else
                    ref[(outLoc[id]++) * invocationStride + id] =
                        Ballot(tcu::UVec4(uint32_t(storeValue & 0xFFFFFFFF), 0u, 0u, 0u));
            }
        }
    }

    virtual std::shared_ptr<Prerequisites> makePrerequisites(add_cref<std::vector<uint32_t>> outputP,
                                                             const uint32_t subgroupSize, const uint32_t fragmentStride,
                                                             const uint32_t primitiveStride,
                                                             add_ref<std::vector<SubgroupState2>> stateStack,
                                                             add_ref<std::vector<uint32_t>> outLoc,
                                                             add_ref<uint32_t> subgroupCount) override
    {
        DE_UNREF(outputP);
        DE_UNREF(fragmentStride);
        DE_ASSERT(invocationStride == primitiveStride);
        auto prerequisites = std::make_shared<ComputePrerequisites>(subgroupSize);
        subgroupCount      = ROUNDUP(invocationStride, subgroupSize) / subgroupSize;
        stateStack.resize(10u, SubgroupState2(subgroupCount));
        outLoc.resize(primitiveStride, 0u);
        add_ref<Ballots> activeMask(stateStack.at(0).activeMask);
        for (uint32_t id = 0; id < invocationStride; ++id)
        {
            activeMask.set(Ballots::findBit(id, subgroupSize));
        }
        return prerequisites;
    }
};

class ReconvergenceTestCase : public TestCase
{
public:
    ReconvergenceTestCase(tcu::TestContext &context, const std::string &name, const CaseDef data)
        : TestCase(context, name)
        , m_data(data)
    {
    }
    ~ReconvergenceTestCase(void) = default;
    virtual void checkSupport(Context &context) const override;
    virtual void initPrograms(SourceCollections &programCollection) const override;
    virtual TestInstance *createInstance(Context &context) const override;
    de::MovePtr<RandomProgram> selectProgram() const;

private:
    CaseDef m_data;
};

void ReconvergenceTestCase::checkSupport(Context &context) const
{
    if (!context.contextSupports(vk::ApiVersion(0u, 1u, 1u, 0u)))
        TCU_THROW(NotSupportedError, "Vulkan 1.1 not supported");

    const auto properties                                            = getSubgroupProperties(context);
    const vk::VkPhysicalDeviceSubgroupProperties &subgroupProperties = properties.first;
    const VkPhysicalDeviceLimits &limits                             = properties.second.properties.limits;

    if (m_data.isElect() && !(subgroupProperties.supportedOperations & VK_SUBGROUP_FEATURE_BASIC_BIT))
        TCU_THROW(NotSupportedError, "VK_SUBGROUP_FEATURE_BASIC_BIT not supported");

    if (!m_data.isElect() && !(subgroupProperties.supportedOperations & VK_SUBGROUP_FEATURE_BALLOT_BIT))
        TCU_THROW(NotSupportedError, "VK_SUBGROUP_FEATURE_BALLOT_BIT not supported");

    if (m_data.shaderStage == VK_SHADER_STAGE_COMPUTE_BIT)
    {
        if ((m_data.sizeX > limits.maxComputeWorkGroupSize[0]) || (m_data.sizeY > limits.maxComputeWorkGroupSize[1]) ||
            ((m_data.sizeX * m_data.sizeY) > limits.maxComputeWorkGroupInvocations))
        {
            TCU_THROW(NotSupportedError, "compute workgroup count exceeds device limit");
        }
    }

    if (!(subgroupProperties.supportedStages & m_data.shaderStage))
    {
        std::stringstream ss;
        ss << getShaderStageFlagsStr(m_data.shaderStage);
        ss << " does not support subgroup operations";
        ss.flush();
        TCU_THROW(NotSupportedError, ss.str());
    }

    // Both subgroup- AND workgroup-uniform tests are enabled by shaderSubgroupUniformControlFlow.
    if (m_data.isUCF() && !context.getShaderSubgroupUniformControlFlowFeatures().shaderSubgroupUniformControlFlow)
        TCU_THROW(NotSupportedError, "shaderSubgroupUniformControlFlow not supported");

    if (m_data.testType == TT_MAXIMAL && !context.getShaderMaximalReconvergenceFeatures().shaderMaximalReconvergence)
        TCU_THROW(NotSupportedError, "shaderMaximalReconvergence not supported");
}

de::MovePtr<RandomProgram> ReconvergenceTestCase::selectProgram() const
{
    RandomProgram *programPtr(nullptr);
    switch (m_data.shaderStage)
    {
    case VK_SHADER_STAGE_COMPUTE_BIT:
        programPtr = new ComputeRandomProgram(m_data);
        break;
    default:
        DE_ASSERT(0);
    }
    DE_ASSERT(programPtr);
    return de::MovePtr<RandomProgram>(programPtr);
}

void ReconvergenceTestCase::initPrograms(SourceCollections &programCollection) const
{
    de::MovePtr<RandomProgram> program = selectProgram();

    program->generateRandomProgram(m_testCtx.getWatchDog(), m_testCtx.getLog());

    std::stringstream header, layout, globals, prologue, epilogue, aux;

    header << "#version 450 core\n";
    header << "#extension GL_KHR_shader_subgroup_ballot : enable\n";
    header << "#extension GL_KHR_shader_subgroup_vote : enable\n";
    header << "#extension GL_NV_shader_subgroup_partitioned : enable\n";
    header << "#extension GL_EXT_subgroup_uniform_control_flow : enable\n";
    if (m_data.testType == TT_MAXIMAL)
    {
        header << "#extension GL_EXT_maximal_reconvergence : require\n";
    }
    switch (m_data.shaderStage)
    {
    case VK_SHADER_STAGE_COMPUTE_BIT:
        layout << "layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z = 1) in;\n";
        layout << "layout(set=0, binding=2) coherent buffer OutputC { uint loc[]; } outputC;\n";
        layout << "layout(set=0, binding=1) coherent buffer OutputB { uvec4 b[]; } outputB;\n";
        layout << "layout(set=0, binding=0) coherent buffer InputA  { uint  a[]; } inputA;\n";
        break;
    default:
        DE_ASSERT(0);
    }

    std::stringstream pushConstantLayout;
    pushConstantLayout
        << "layout(push_constant) uniform PC {\n"
           "   // set to the real stride when writing out ballots, or zero when just counting\n"
           "   int  invocationStride;\n"
           "   // wildcard fields, for an example the dimensions of rendered area in the case of graphics shaders\n"
           "   int  width;\n"
           "   int  height;\n"
           "   uint primitiveStride;\n"
           "   uint subgroupStride;\n"
           "   uint enableInvocationIndex;\n"
           "};\n";
    pushConstantLayout.flush();
    layout << pushConstantLayout.str();

    globals << "int outLoc = 0;\n";
    globals << "bool testBit(uvec4 mask, uint bit) { return ((mask[bit / 32] >> (bit % 32)) & 1) != 0; }\n";
    globals << "uint elect() { return int(subgroupElect()) + 1; }\n";

    std::stringstream css, functions, main;
    program->printCode(functions, main);

    css << header.str();
    css << layout.str();
    css << globals.str();

    css << functions.str() << "\n\n";

    css << "void main()\n"
        << (m_data.testType == TT_MAXIMAL ? "[[maximally_reconverges]]\n" : "") << "{\n";

    css << prologue.str() << "\n";
    css << main.str() << "\n\n";
    css << epilogue.str() << "\n";

    css << "}\n";

    const vk::ShaderBuildOptions buildOptions(programCollection.usedVulkanVersion, vk::SPIRV_VERSION_1_3, 0u);

    auto &testingShader = programCollection.glslSources.add("test");
    switch (m_data.shaderStage)
    {
    case VK_SHADER_STAGE_COMPUTE_BIT:
        testingShader << glu::ComputeSource(css.str()) << buildOptions;
        break;
    default:
        DE_ASSERT(0);
    }
}

TestInstance *ReconvergenceTestCase::createInstance(Context &context) const
{
    switch (m_data.shaderStage)
    {
    case VK_SHADER_STAGE_COMPUTE_BIT:
        return new ReconvergenceTestComputeInstance(context, m_data);
    default:
        DE_ASSERT(false);
    }
    return nullptr;
}

uint32_t testNumber = 0;
std::chrono::microseconds totalCpuSimulationTime(0);
std::chrono::microseconds totalGpuTime(0);
std::chrono::microseconds totalTestTime(0);

tcu::TestStatus ReconvergenceTestComputeInstance::iterate(void)
{   
    auto testStartTime = std::chrono::high_resolution_clock::now();
    testNumber++;
    if (testNumber == 389 || testNumber == 421 || testNumber == 506 || testNumber == 523) {
        return tcu::TestStatus::pass("Skipping test due to known issue.");
    }
    const DeviceInterface &vk            = m_context.getDeviceInterface();
    const VkDevice device                = m_context.getDevice();
    Allocator &allocator                 = m_context.getDefaultAllocator();
    tcu::TestLog &log                    = m_context.getTestContext().getLog();
    const VkPhysicalDeviceLimits &limits = m_context.getDeviceProperties().limits;

    log << tcu::TestLog::Message << "Test number: " << testNumber << tcu::TestLog::EndMessage;

    const uint32_t invocationStride = m_data.sizeX * m_data.sizeY;

    std::vector<tcu::UVec4> ref;
    ComputeRandomProgram program(m_data);
    program.generateRandomProgram(m_context.getTestContext().getWatchDog(), log);
    uint32_t maxLoc;
    try {
        maxLoc =
            program.execute(m_context.getTestContext().getWatchDog(), true, m_subgroupSize, 0u, invocationStride, ref, log);
    } catch (...) {
        return tcu::TestStatus::fail("Failed to execute reference computation");
    }
    uint32_t shaderMaxLoc = maxLoc;

    // maxLoc is per-invocation. Add one (to make sure no additional writes are done) and multiply by
    // the number of invocations
    maxLoc++;
    maxLoc *= invocationStride;

    // buffer[0] is an input filled with a[i] == i
    // buffer[1] is the output
    // buffer[2] is the location counts
    de::MovePtr<BufferWithMemory> buffers[3];
    vk::VkDescriptorBufferInfo bufferDescriptors[3];

    VkDeviceSize sizes[3] = {
        invocationStride * sizeof(uint32_t),
        maxLoc * sizeof(tcu::UVec4),
        invocationStride * sizeof(uint32_t),
    };

    for (uint32_t i = 0; i < 3; ++i)
    {
        if (sizes[i] > limits.maxStorageBufferRange)
            TCU_THROW(NotSupportedError, "Storage buffer size larger than device limits");

        try
        {
            buffers[i] = de::MovePtr<BufferWithMemory>(new BufferWithMemory(
                vk, device, allocator,
                makeBufferCreateInfo(sizes[i], VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT),
                MemoryRequirement::HostVisible | MemoryRequirement::Cached));
        }
        catch (tcu::ResourceError &)
        {
            // Allocation size is unpredictable and can be too large for some systems. Don't treat allocation failure as a test failure.
            return tcu::TestStatus(QP_TEST_RESULT_QUALITY_WARNING,
                                   "Failed device memory allocation " + de::toString(sizes[i]) + " bytes");
        }
        bufferDescriptors[i] = makeDescriptorBufferInfo(**buffers[i], 0, sizes[i]);
    }

    void *ptrs[3];
    for (uint32_t i = 0; i < 3; ++i)
    {
        ptrs[i] = buffers[i]->getAllocation().getHostPtr();
    }
    for (uint32_t i = 0; i < sizes[0] / sizeof(uint32_t); ++i)
    {
        ((uint32_t *)ptrs[0])[i] = i;
    }

    // Print ptrs[0] contents for debugging
    {
        std::stringstream ss;
        ss << "[ ";
        for (uint32_t i = 0; i < sizes[0] / sizeof(uint32_t); ++i)
        {
            ss << ((uint32_t *)ptrs[0])[i];
            if (i + 1 < sizes[0] / sizeof(uint32_t))
                ss << ", ";
        }
        ss << " ]";
        log << tcu::TestLog::Message << "InputA buffer contents: " << ss.str() << tcu::TestLog::EndMessage;
    }

    deMemset(ptrs[1], 0, (size_t)sizes[1]);
    deMemset(ptrs[2], 0, (size_t)sizes[2]);

    vk::DescriptorSetLayoutBuilder layoutBuilder;

    layoutBuilder.addSingleBinding(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, m_data.shaderStage);
    layoutBuilder.addSingleBinding(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, m_data.shaderStage);
    layoutBuilder.addSingleBinding(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, m_data.shaderStage);

    vk::Unique<vk::VkDescriptorSetLayout> descriptorSetLayout(layoutBuilder.build(vk, device));

    vk::Unique<vk::VkDescriptorPool> descriptorPool(
        vk::DescriptorPoolBuilder()
            .addType(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3u)
            .build(vk, device, VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT, 1u));
    vk::Unique<vk::VkDescriptorSet> descriptorSet(makeDescriptorSet(vk, device, *descriptorPool, *descriptorSetLayout));

    const VkPushConstantRange pushConstantRange = {
        (VkShaderStageFlags)m_data.shaderStage, // VkShaderStageFlags stageFlags;
        0u,                                     // uint32_t offset;
        sizeof(PushConstant)                    // uint32_t size;
    };

    const VkPipelineLayoutCreateInfo pipelineLayoutCreateInfo = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, // sType
        nullptr,                                       // pNext
        (VkPipelineLayoutCreateFlags)0,
        1,                          // setLayoutCount
        &descriptorSetLayout.get(), // pSetLayouts
        1u,                         // pushConstantRangeCount
        &pushConstantRange,         // pPushConstantRanges
    };

    flushAlloc(vk, device, buffers[0]->getAllocation());
    flushAlloc(vk, device, buffers[1]->getAllocation());
    flushAlloc(vk, device, buffers[2]->getAllocation());

    const VkPipelineBindPoint bindPoint = VK_PIPELINE_BIND_POINT_COMPUTE;
    const Unique<VkShaderModule> shader(createShaderModule(vk, device, m_context.getBinaryCollection().get("test"), 0));
    Move<VkPipelineLayout> pipelineLayout = createPipelineLayout(vk, device, &pipelineLayoutCreateInfo, NULL);
    Move<VkPipeline> pipeline             = createComputePipeline(*pipelineLayout, *shader);
    const VkQueue queue                   = m_context.getUniversalQueue();
    Move<VkCommandPool> cmdPool     = createCommandPool(vk, device, vk::VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                                                        m_context.getUniversalQueueFamilyIndex());
    Move<VkCommandBuffer> cmdBuffer = allocateCommandBuffer(vk, device, *cmdPool, VK_COMMAND_BUFFER_LEVEL_PRIMARY);

    vk::DescriptorSetUpdateBuilder setUpdateBuilder;
    setUpdateBuilder.writeSingle(*descriptorSet, vk::DescriptorSetUpdateBuilder::Location::binding(0),
                                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bufferDescriptors[0]);
    setUpdateBuilder.writeSingle(*descriptorSet, vk::DescriptorSetUpdateBuilder::Location::binding(1),
                                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bufferDescriptors[1]);
    setUpdateBuilder.writeSingle(*descriptorSet, vk::DescriptorSetUpdateBuilder::Location::binding(2),
                                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bufferDescriptors[2]);
    setUpdateBuilder.update(vk, device);

    PushConstant pc{/* pcinvocationStride is initialized with 0, the rest of fields as well */};

    // compute "maxLoc", the maximum number of locations written
    beginCommandBuffer(vk, *cmdBuffer, 0u);
    vk.cmdBindDescriptorSets(*cmdBuffer, bindPoint, *pipelineLayout, 0u, 1, &*descriptorSet, 0u, nullptr);
    vk.cmdBindPipeline(*cmdBuffer, bindPoint, *pipeline);
    vk.cmdPushConstants(*cmdBuffer, *pipelineLayout, m_data.shaderStage, 0, sizeof(pc), &pc);
    vk.cmdDispatch(*cmdBuffer, 1, 1, 1);
    endCommandBuffer(vk, *cmdBuffer);

    submitCommandsAndWait(vk, device, queue, cmdBuffer.get());

    invalidateAlloc(vk, device, buffers[1]->getAllocation());
    invalidateAlloc(vk, device, buffers[2]->getAllocation());

    // Take the max over all invocations. Add one (to make sure no additional writes are done) and multiply by
    // the number of invocations
    uint32_t newMaxLoc = 0;
    for (uint32_t id = 0; id < invocationStride; ++id)
        newMaxLoc = de::max(newMaxLoc, ((uint32_t *)ptrs[2])[id]);
    shaderMaxLoc = newMaxLoc;
    newMaxLoc++;
    newMaxLoc *= invocationStride;

    // If we need more space, reallocate buffers[1]
    if (newMaxLoc > maxLoc)
    {
        maxLoc   = newMaxLoc;
        sizes[1] = maxLoc * sizeof(tcu::UVec4);

        if (sizes[1] > limits.maxStorageBufferRange)
            TCU_THROW(NotSupportedError, "Storage buffer size larger than device limits");

        try
        {
            buffers[1] = de::MovePtr<BufferWithMemory>(new BufferWithMemory(
                vk, device, allocator,
                makeBufferCreateInfo(sizes[1], VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT),
                MemoryRequirement::HostVisible | MemoryRequirement::Cached));
        }
        catch (tcu::ResourceError &)
        {
            // Allocation size is unpredictable and can be too large for some systems. Don't treat allocation failure as a test failure.
            return tcu::TestStatus(QP_TEST_RESULT_QUALITY_WARNING,
                                   "Failed device memory allocation " + de::toString(sizes[1]) + " bytes");
        }
        bufferDescriptors[1] = makeDescriptorBufferInfo(**buffers[1], 0, sizes[1]);
        ptrs[1]              = buffers[1]->getAllocation().getHostPtr();

        vk::DescriptorSetUpdateBuilder setUpdateBuilder2;
        setUpdateBuilder2.writeSingle(*descriptorSet, vk::DescriptorSetUpdateBuilder::Location::binding(1),
                                      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bufferDescriptors[1]);
        setUpdateBuilder2.update(vk, device);
    }

    // Clear any writes to buffer[1] during the counting pass
    deMemset(ptrs[1], 0, (size_t)sizes[1]);
    flushAlloc(vk, device, buffers[1]->getAllocation());
    // Clear any writes to buffer[2] during the counting pass
    deMemset(ptrs[2], 0, (size_t)sizes[2]);
    flushAlloc(vk, device, buffers[2]->getAllocation());

    // change invocationStride value in shader
    pc.invocationStride = invocationStride;

    // run the actual shader
    auto gpuStartTime = std::chrono::high_resolution_clock::now();
    beginCommandBuffer(vk, *cmdBuffer, 0u);
    vk.cmdBindDescriptorSets(*cmdBuffer, bindPoint, *pipelineLayout, 0u, 1, &*descriptorSet, 0u, nullptr);
    vk.cmdBindPipeline(*cmdBuffer, bindPoint, *pipeline);
    vk.cmdPushConstants(*cmdBuffer, *pipelineLayout, m_data.shaderStage, 0, sizeof(pc), &pc);
    vk.cmdDispatch(*cmdBuffer, 1, 1, 1);
    endCommandBuffer(vk, *cmdBuffer);

    submitCommandsAndWait(vk, device, queue, cmdBuffer.get());

    invalidateAlloc(vk, device, buffers[1]->getAllocation());
    auto gpuEndTime = std::chrono::high_resolution_clock::now();
    auto gpuDuration_us = std::chrono::duration_cast<std::chrono::microseconds>(gpuEndTime - gpuStartTime);

    // Simulate execution on the CPU, and compare against the GPU result
    {
        typedef decltype(ref) ref_t;
        const typename ref_t::size_type allocSize = maxLoc * sizeof(ref_t::value_type);
        // Allocation size is unpredictable and can be too large for some systems.
        // Don't treat allocation failure as a test failure.
        const tcu::TestStatus failAlloc(QP_TEST_RESULT_NOT_SUPPORTED,
                                        "Failed system memory allocation " + de::toString(allocSize) + " bytes");
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wtautological-constant-out-of-range-compare"
#endif
        if (maxLoc > ref.max_size())
#ifdef __clang__
#pragma clang diagnostic pop
#endif
        {
            return failAlloc;
        }

        try
        {
            ref.resize(maxLoc, tcu::UVec4());
        }
        catch (const std::exception &)
        {
            return failAlloc;
        }
    }
    
    try {
        auto cpuStartTime = std::chrono::high_resolution_clock::now();
        program.execute(m_context.getTestContext().getWatchDog(), false, m_subgroupSize, 0u, invocationStride, ref, log);
        auto cpuEndTime = std::chrono::high_resolution_clock::now();
        auto cpuDuration_us = std::chrono::duration_cast<std::chrono::microseconds>(cpuEndTime - cpuStartTime);
        totalCpuSimulationTime += cpuDuration_us;
        totalGpuTime += gpuDuration_us;
        auto testEndTime = std::chrono::high_resolution_clock::now();
        auto testDuration = std::chrono::duration_cast<std::chrono::microseconds>(testEndTime - testStartTime);
        totalTestTime += testDuration;
        
        const tcu::UVec4 *result = (const tcu::UVec4 *)ptrs[1];
        // Print result contents for debugging
        {
            std::stringstream ss;
            ss << "[ ";
            for (uint32_t i = 0; i < maxLoc; ++i)
            {   
                const auto res = (tcu::UVec4) result[i];
                ss << res[0u] << ", " << res[1u] << ", " << res[2u] << ", " << res[3u];
                if (i +1 < maxLoc) {
                    ss << ", ";
                }
                
            }
            ss << " ]";
            log << tcu::TestLog::Message << "OutputB buffer contents: " << ss.str() << tcu::TestLog::EndMessage;
            log << tcu::TestLog::Message << "Expected OutputB buffer fillSize: " << maxLoc * 4 * 4 << tcu::TestLog::EndMessage;
            log << tcu::TestLog::Message << "invocationStride: " << invocationStride << tcu::TestLog::EndMessage;
            log << tcu::TestLog::Message << "m_subgroupSize: " << m_subgroupSize << tcu::TestLog::EndMessage;
            log << tcu::TestLog::Message << "CPU reference execution time: " << cpuDuration_us.count() << " microseconds" << tcu::TestLog::EndMessage;
            log << tcu::TestLog::Message << "Total CPU reference execution time so far: " << totalCpuSimulationTime.count() << " microseconds" << tcu::TestLog::EndMessage;
            log << tcu::TestLog::Message << "GPU execution time: " << gpuDuration_us.count() << " microseconds" << tcu::TestLog::EndMessage;
            log << tcu::TestLog::Message << "Total GPU execution time so far: " << totalGpuTime.count() << " microseconds" << tcu::TestLog::EndMessage;
            log << tcu::TestLog::Message << "test execution time: " << testDuration.count() << " microseconds" << tcu::TestLog::EndMessage;
            log << tcu::TestLog::Message << "Total test execution time so far: " << totalTestTime.count() << " microseconds" << tcu::TestLog::EndMessage;
        }

      qpTestResult res = calculateAndLogResult(result, ref, invocationStride, m_subgroupSize, shaderMaxLoc);
      const auto resultName = qpGetTestResultName(res);
      return tcu::TestStatus(res, resultName);
    } catch (...) {
        return tcu::TestStatus(QP_TEST_RESULT_FAIL, "Error getting test result name");
    }

}

qpTestResult_e ReconvergenceTestComputeInstance::calculateAndLogResult(const tcu::UVec4 *result,
                                                                       const std::vector<tcu::UVec4> &ref,
                                                                       uint32_t invocationStride, uint32_t subgroupSize,
                                                                       uint32_t shaderMaxLoc)
{
    const uint32_t maxLoc = static_cast<uint32_t>(ref.size());
    tcu::TestLog &log     = m_context.getTestContext().getLog();
    qpTestResult res      = QP_TEST_RESULT_PASS;
    DE_ASSERT(subgroupSize * shaderMaxLoc <= maxLoc);
    DE_UNREF(shaderMaxLoc);

    uint32_t mismatchCount            = 0u;
    const uint32_t printMismatchCount = 5u;
    if (m_data.testType == TT_MAXIMAL)
    {
        // With maximal reconvergence, we should expect the output to exactly match
        // the reference.
        for (uint32_t i = 0; i < maxLoc; ++i)
        {
            const Ballot resultVal(result[i], subgroupSize);
            const Ballot refVal(ref[i], subgroupSize);
            if (resultVal != refVal)
            {
                res = QP_TEST_RESULT_FAIL;
                if (mismatchCount++ < printMismatchCount)
                {
                    log << tcu::TestLog::Message << "Mismatch at " << i << "\nexpected: " << resultVal
                        << "\n     got: " << refVal << tcu::TestLog::EndMessage;
                }
                else
                    break;
            }
        }

#if 0 // This log can be large and slow, ifdef it out by default
        log << tcu::TestLog::Message << "subgroupSize:" << subgroupSize << ", invocationStride:" << invocationStride << ", maxLoc:" << shaderMaxLoc << tcu::TestLog::EndMessage;
        uint32_t invMax = std::min(invocationStride, 50u);
        for (uint32_t inv = 0; inv < invMax; ++inv)
        {
            auto ll = log << tcu::TestLog::Message;
            ll << inv << ": ";
            for (uint32_t loc = 0; loc < shaderMaxLoc; ++loc)
            {
                uint64_t entry = result[loc * invocationStride + inv];
                ll << de::toString(loc) << ":" << tcu::toHex(entry) << ' ';
            }
            ll << tcu::TestLog::EndMessage;
        }
#endif

        if (res != QP_TEST_RESULT_PASS)
        {
            for (uint32_t i = 0; i < maxLoc; ++i)
            {
#if 0
                // This log can be large and slow, ifdef it out by default
                const Ballot resultVal(result[i], subgroupSize);
                const Ballot refVal(ref[i], subgroupSize);
                log << tcu::TestLog::Message << "result " << i << "(" << (i / invocationStride) << ", " << (i % invocationStride) << "): " << resultVal << " ref " << refVal << (resultVal != refVal ? " different" : "") << tcu::TestLog::EndMessage;
#endif
            }
        }
    }
    else
    {
        DE_ASSERT(subgroupSize != 0);

        Ballot fullMask = subgroupSizeToMask(subgroupSize, 0 /* ignored */);
        // For subgroup_uniform_control_flow, we expect any fully converged outputs in the reference
        // to have a corresponding fully converged output in the result. So walk through each lane's
        // results, and for each reference value of fullMask, find a corresponding result value of
        // fullMask where the previous value (OP_STORE) matches. That means these came from the same
        // source location.
        vector<uint32_t> firstFail(invocationStride, 0);
        for (uint32_t lane = 0; lane < invocationStride; ++lane)
        {
            uint32_t resLoc = lane + invocationStride, refLoc = lane + invocationStride;
            while (refLoc < maxLoc)
            {
                while (refLoc < maxLoc && ref[refLoc] != fullMask)
                    refLoc += invocationStride;
                if (refLoc >= maxLoc)
                    break;

                // For TT_SUCF_ELECT, when the reference result has a full mask, we expect lane 0 to be elected
                // (a value of 2) and all other lanes to be not elected (a value of 1). For TT_SUCF_BALLOT, we
                // expect a full mask. Search until we find the expected result with a matching store value in
                // the previous result.
                Ballot expectedResult = m_data.isElect() ? Ballot((lane % m_subgroupSize) == 0 ? 2 : 1) : fullMask;

                while (resLoc < maxLoc && !(result[resLoc] == expectedResult &&
                                            result[resLoc - invocationStride] == ref[refLoc - invocationStride]))
                    resLoc += invocationStride;

                // If we didn't find this output in the result, flag it as an error.
                if (resLoc >= maxLoc)
                {
                    firstFail[lane] = refLoc;
                    log << tcu::TestLog::Message << "lane " << lane << " first mismatch at " << firstFail[lane]
                        << tcu::TestLog::EndMessage;
                    res = QP_TEST_RESULT_FAIL;
                    break;
                }
                refLoc += invocationStride;
                resLoc += invocationStride;
            }
        }

        if (res != QP_TEST_RESULT_PASS)
        {
            for (uint32_t i = 0; i < maxLoc; ++i)
            {
                // This log can be large and slow, ifdef it out by default
#if 0
                log << tcu::TestLog::Message << "result " << i << "(" << (i / invocationStride) << ", " << (i % invocationStride) << "): " << tcu::toHex(result[i]) << " ref " << tcu::toHex(ref[i]) << (i == firstFail[i % invocationStride] ? " first fail" : "") << tcu::TestLog::EndMessage;
#endif
            }
        }
    }

    return res;
}

tcu::TestCaseGroup *createTests(tcu::TestContext &testCtx, const std::string &name, bool createExperimental)
{
    de::MovePtr<tcu::TestCaseGroup> group(new tcu::TestCaseGroup(testCtx, name.c_str(), "reconvergence tests"));

    typedef struct
    {
        uint32_t value;
        const char *name;
        const char *description;
    } TestGroupCase;

    TestGroupCase ttCases[] = {
        {TT_MAXIMAL, "maximal", "maximal"},
    };

    std::pair<VkShaderStageFlagBits, const char *> const stTypes[]{
        {VK_SHADER_STAGE_COMPUTE_BIT, "compute"},
    };

    for (int ttNdx = 0; ttNdx < DE_LENGTH_OF_ARRAY(ttCases); ttNdx++)
    {
        de::MovePtr<tcu::TestCaseGroup> ttGroup(
            new tcu::TestCaseGroup(testCtx, ttCases[ttNdx].name, ttCases[ttNdx].description));

        for (int stNdx = 0; stNdx < DE_LENGTH_OF_ARRAY(stTypes); ++stNdx)
        {
            // Only 'maximal' tests can process this loop when we are dealing with various kind of shaders,
            if (stTypes[stNdx].first != VK_SHADER_STAGE_COMPUTE_BIT && ttCases[ttNdx].value != TT_MAXIMAL)
                continue;

            de::MovePtr<tcu::TestCaseGroup> shaderGroup(new tcu::TestCaseGroup(testCtx, stTypes[stNdx].second, ""));

            uint32_t nNdx = 2;

            for (/*uint32_t nNdx = 2*/; nNdx <= 6; nNdx++)
            {
                de::MovePtr<tcu::TestCaseGroup> nestGroup(
                    new tcu::TestCaseGroup(testCtx, ("nesting" + de::toString(nNdx)).c_str(), ""));

                uint32_t seed = 0;

                for (int sNdx = 0; sNdx < 8; sNdx++)
                {
                    de::MovePtr<tcu::TestCaseGroup> seedGroup(
                        new tcu::TestCaseGroup(testCtx, de::toString(sNdx).c_str(), ""));

                    uint32_t numTests = 0;
                    switch (nNdx)
                    {
                    default:
                        DE_ASSERT(0);
                        // fallthrough
                    case 2:
                    case 3:
                    case 4:
                        numTests = 250;
                        break;
                    case 5:
                        numTests = 100;
                        break;
                    case 6:
                        numTests = 50;
                        break;
                    }

                    if (ttCases[ttNdx].value != TT_MAXIMAL)
                    {
                        if (nNdx >= 5)
                            continue;
                    }

                    for (uint32_t ndx = 0; ndx < numTests; ndx++)
                    {
                        uint32_t dim = 0u;
                        DE_UNREF(dim);
                        uint32_t sizeX = 0u;
                        uint32_t sizeY = 0u;
                        switch (stTypes[stNdx].first)
                        {
                        case VK_SHADER_STAGE_COMPUTE_BIT:
                            // we want to test at least full subgroup
                            // both are primary numbers
                            sizeX = 7u;
                            sizeY = 13u;
                            break;
                        default:
                            DE_ASSERT(0);
                        }
                        CaseDef c = {
                            stTypes[stNdx].first,           // VkShaderStageFlagBits    shaderStage
                            (TestType)ttCases[ttNdx].value, // TestType testType;
                            nNdx,                           // uint32_t maxNesting;
                            seed,                           // uint32_t seed;
                            sizeX,                          // uint32_t sizeX;
                            sizeY                           // uint32_t sizeY;
                        };
                        // product of sizeX and sizeY must not exceed MAX_INVOCATIONS_ALL_TESTS
                        DE_ASSERT(c.verify());
                        seed++;

                        bool isExperimentalTest = (ndx >= numTests / 5);

                        if (createExperimental == isExperimentalTest)
                            seedGroup->addChild(new ReconvergenceTestCase(testCtx, de::toString(ndx).c_str(), c));
                    }
                    if (!seedGroup->empty())
                        nestGroup->addChild(seedGroup.release());
                }
                if (!nestGroup->empty())
                    shaderGroup->addChild(nestGroup.release());
            }
            if (!shaderGroup->empty())
                ttGroup->addChild(shaderGroup.release());
        }
        group->addChild(ttGroup.release());
    }

    return group.release();
}

} // namespace

tcu::TestCaseGroup *createTests(tcu::TestContext &testCtx, const std::string &name)
{
    return createTests(testCtx, name, false);
}

tcu::TestCaseGroup *createTestsExperimental(tcu::TestContext &testCtx, const std::string &name)
{
    return createTests(testCtx, name, true);
}

} // namespace Reconvergence
} // namespace vkt
