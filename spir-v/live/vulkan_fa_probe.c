// Live Vulkan probe for ggml flash-attention SPIR-V (Task B runtime confirmation).
//
// Runs the *emitted* shader (flash_attn.spv or flash_attn_cm2.spv) on a real
// device with the Lean model's exact fixture (push bytes, Q/K/V buffers, spec
// constants) and dumps the O buffer so outputs can be diffed against
// `RunModel` / `Run` and between GPUs.
//
// Build:  gcc -O2 -o vulkan_fa_probe vulkan_fa_probe.c -lvulkan
// Usage:  vulkan_fa_probe --list
//         vulkan_fa_probe --device <name-substring> --spv FILE --spec FILE \
//             --push FILE --q FILE --k FILE --v FILE --dispatch X Y Z \
//             [--m FILE --s FILE] --out FILE
// spec FILE: lines "id value" (u32).  push FILE: raw 128 bytes.
// Buffers are zero-filled to 64 KiB then overlaid with the file contents.
// Output FILE: first 64 O bytes as hex + first 16 f32 words as "%.9g".
#define VK_USE_PLATFORM_XLIB_KHR 1
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>

#define BUF_SIZE (64 * 1024)
#define NBUF 10

static void die(const char *msg, VkResult r) {
    fprintf(stderr, "FATAL %s: VkResult=%d\n", msg, (int)r);
    exit(1);
}

static void *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    void *p = malloc(n ? n : 1);
    if (n && fread(p, 1, n, f) != (size_t)n) { fprintf(stderr, "short read %s\n", path); exit(1); }
    fclose(f); *len = (size_t)n;
    return p;
}

int main(int argc, char **argv) {
    const char *devSub = NULL, *spvPath = NULL, *specPath = NULL, *pushPath = NULL;
    const char *qPath = NULL, *kPath = NULL, *vPath = NULL, *outPath = NULL;
    uint32_t dx = 1, dy = 1, dz = 1;
    int listOnly = 0, nRepeat = 1, canary = 0;
    uint32_t reqSubgroup = 0;
    size_t dumpBytes = 8192, canaryFrom = 8192;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--list")) listOnly = 1;
        else if (!strcmp(argv[i], "--device")) devSub = argv[++i];
        else if (!strcmp(argv[i], "--spv")) spvPath = argv[++i];
        else if (!strcmp(argv[i], "--spec")) specPath = argv[++i];
        else if (!strcmp(argv[i], "--push")) pushPath = argv[++i];
        else if (!strcmp(argv[i], "--q")) qPath = argv[++i];
        else if (!strcmp(argv[i], "--k")) kPath = argv[++i];
        else if (!strcmp(argv[i], "--v")) vPath = argv[++i];
        else if (!strcmp(argv[i], "--dispatch")) {
            dx = (uint32_t)atoi(argv[++i]); dy = (uint32_t)atoi(argv[++i]); dz = (uint32_t)atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--out")) outPath = argv[++i];
        else if (!strcmp(argv[i], "--repeat")) nRepeat = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--canary")) canary = 1;
        else if (!strcmp(argv[i], "--dump")) dumpBytes = (size_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--canary-from")) canaryFrom = (size_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--required-subgroup")) reqSubgroup = (uint32_t)atoi(argv[++i]);
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 2; }
    }
    if (dumpBytes > BUF_SIZE) dumpBytes = BUF_SIZE;
    if (canaryFrom > BUF_SIZE) canaryFrom = BUF_SIZE;

    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL,
        "spirv-live-probe", 1, "spirv-live-probe", 1, VK_API_VERSION_1_1};
    VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, 0, &app, 0, NULL};
    VkInstance inst;
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) die("vkCreateInstance", -1);

    uint32_t npd = 0;
    vkEnumeratePhysicalDevices(inst, &npd, NULL);
    VkPhysicalDevice *pds = calloc(npd, sizeof(*pds));
    vkEnumeratePhysicalDevices(inst, &npd, pds);
    if (listOnly) {
        for (uint32_t i = 0; i < npd; i++) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(pds[i], &p);
            printf("DEVICE[%u] id=%04x:%04x name=\"%s\" api=%u.%u.%u\n", i,
                   p.deviceID >> 16, p.deviceID & 0xffff, p.deviceName,
                   VK_API_VERSION_MAJOR(p.apiVersion), VK_API_VERSION_MINOR(p.apiVersion),
                   VK_API_VERSION_PATCH(p.apiVersion));
        }
        return 0;
    }
    if (!devSub || !spvPath || !specPath || !pushPath || !outPath) {
        fprintf(stderr, "need --device --spv --spec --push --out\n"); return 2;
    }

    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties chosen;
    for (uint32_t i = 0; i < npd; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(pds[i], &p);
        if (strstr(p.deviceName, devSub)) { pd = pds[i]; chosen = p; break; }
    }
    if (!pd) { fprintf(stderr, "no device matching '%s'\n", devSub); return 1; }

    uint32_t nqf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, NULL);
    VkQueueFamilyProperties *qf = calloc(nqf, sizeof(*qf));
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qf);
    uint32_t qfi = UINT32_MAX;
    for (uint32_t i = 0; i < nqf; i++)
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfi = i; break; }
    if (qfi == UINT32_MAX) { fprintf(stderr, "no compute queue\n"); return 1; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo dqci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, qfi, 1, &prio};

    // Enable cooperative-matrix device extensions when present (required for the
    // cm2 shader's OpCooperativeMatrix*NV/KHR instructions) plus the storage/FP
    // features the module's capabilities need.  Query-then-enable: anything the
    // device does not advertise stays false.
    uint32_t nde = 0;
    vkEnumerateDeviceExtensionProperties(pd, NULL, &nde, NULL);
    VkExtensionProperties *deps = calloc(nde ? nde : 1, sizeof(*deps));
    vkEnumerateDeviceExtensionProperties(pd, NULL, &nde, deps);
    static const char *wantExts[] = {
        "VK_KHR_cooperative_matrix",
        "VK_NV_cooperative_matrix2",
        "VK_EXT_cooperative_matrix_maintenance1",
        "VK_EXT_subgroup_size_control",
    };
    const char *enabledExts[8]; uint32_t nEnabled = 0;
    printf("DEVICE_EXTENSIONS_ENABLED=");
    for (size_t w = 0; w < sizeof(wantExts) / sizeof(wantExts[0]); w++)
        for (uint32_t e = 0; e < nde; e++)
            if (!strcmp(wantExts[w], deps[e].extensionName) && nEnabled < 8) {
                enabledExts[nEnabled++] = wantExts[w];
                printf("%s ", wantExts[w]);
            }
    printf("\n");

    bool hasCoopmatKhr = false, hasSubgroupCtl = false;
    for (uint32_t i = 0; i < nEnabled; i++) {
        if (!strcmp(enabledExts[i], "VK_KHR_cooperative_matrix")) hasCoopmatKhr = true;
        if (!strcmp(enabledExts[i], "VK_EXT_subgroup_size_control")) hasSubgroupCtl = true;
    }
    VkPhysicalDeviceVulkanMemoryModelFeatures mmf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES};
    VkPhysicalDevice16BitStorageFeatures f16s = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    VkPhysicalDevice8BitStorageFeatures f8s = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES};
    VkPhysicalDeviceFloat16Int8FeaturesKHR f16i8 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT16_INT8_FEATURES_KHR};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceSubgroupSizeControlFeaturesEXT sscf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT};
    VkPhysicalDeviceFeatures2 sup2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    sup2.pNext = &mmf; mmf.pNext = &f16s; f16s.pNext = &f8s; f8s.pNext = &f16i8;
    f16i8.pNext = &cmf; cmf.pNext = &sscf;
    vkGetPhysicalDeviceFeatures2(pd, &sup2);

    VkPhysicalDeviceVulkanMemoryModelFeatures emmf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES};
    VkPhysicalDevice16BitStorageFeatures ef16s = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    VkPhysicalDevice8BitStorageFeatures ef8s = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES};
    VkPhysicalDeviceFloat16Int8FeaturesKHR ef16i8 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT16_INT8_FEATURES_KHR};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR ecmf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceSubgroupSizeControlFeaturesEXT esscf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT};
    emmf.pNext = &ef16s; ef16s.pNext = &ef8s; ef8s.pNext = &ef16i8;
    ef16i8.pNext = &ecmf; ecmf.pNext = &esscf;
    emmf.vulkanMemoryModel = mmf.vulkanMemoryModel;
    ef16s.storageBuffer16BitAccess = f16s.storageBuffer16BitAccess;
    ef8s.storageBuffer8BitAccess = f8s.storageBuffer8BitAccess;
    ef16i8.shaderFloat16 = f16i8.shaderFloat16;
    if (hasCoopmatKhr) {
        ecmf.cooperativeMatrix = cmf.cooperativeMatrix;
        /* keep robust-buffer-access behavior consistent with feats.robustBufferAccess below */
        ecmf.cooperativeMatrixRobustBufferAccess = cmf.cooperativeMatrixRobustBufferAccess;
    }
    if (hasSubgroupCtl) {
        esscf.subgroupSizeControl = sscf.subgroupSizeControl;
        esscf.computeFullSubgroups = sscf.computeFullSubgroups;
    }
    printf("FEATURES_ENABLED=vulkanMemoryModel=%u storageBuffer16BitAccess=%u storageBuffer8BitAccess=%u shaderFloat16=%u cooperativeMatrix=%u subgroupSizeControl=%u\n",
           emmf.vulkanMemoryModel, ef16s.storageBuffer16BitAccess, ef8s.storageBuffer8BitAccess, ef16i8.shaderFloat16,
           ecmf.cooperativeMatrix, esscf.subgroupSizeControl);

    VkPhysicalDeviceFeatures feats = {0};
    feats.robustBufferAccess = VK_TRUE;   // tiny fixture may read outside logical extents
    VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, NULL, 0, 1, &dqci,
        nEnabled, enabledExts, 0, NULL, &feats};
    dci.pNext = &emmf;
    VkDevice dev;
    if (vkCreateDevice(pd, &dci, NULL, &dev) != VK_SUCCESS) die("vkCreateDevice", -1);
    VkQueue queue;
    vkGetDeviceQueue(dev, qfi, 0, &queue);

    // ---- inputs ----
    size_t pushLen = 0, qLen = 0, kLen = 0, vLen = 0;
    unsigned char *push = read_file(pushPath, &pushLen);
    if (pushLen != 128) { fprintf(stderr, "push must be 128 bytes, got %zu\n", pushLen); return 1; }
    unsigned char *qin = qPath ? read_file(qPath, &qLen) : NULL;
    unsigned char *kin = kPath ? read_file(kPath, &kLen) : NULL;
    unsigned char *vin = vPath ? read_file(vPath, &vLen) : NULL;

    // spec constants: "id value" lines -> VkSpecializationInfo (ids assumed 0..17)
    size_t specLen = 0;
    char *specTxt = read_file(specPath, &specLen);
    uint32_t specData[64]; memset(specData, 0, sizeof(specData));
    VkSpecializationMapEntry entries[64]; uint32_t nent = 0;
    char *save = NULL;
    for (char *line = strtok_r(specTxt, "\n", &save); line;
         line = strtok_r(NULL, "\n", &save)) {
        unsigned id = 0, val = 0;
        if (sscanf(line, "%u %u", &id, &val) == 2 && id < 64) {
            entries[nent].constantID = id;
            entries[nent].offset = id * 4;
            entries[nent].size = 4;
            specData[id] = val;
            nent++;
        }
    }
    VkSpecializationInfo specInfo = {nent, entries, sizeof(specData), specData};

    // ---- buffers: [Q,K,V,O,M,S,MO,KI,BT,BI] bindings 0..9 ----
    VkBuffer bufs[NBUF]; VkDeviceMemory mems[NBUF];
    for (int b = 0; b < NBUF; b++) {
        VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, BUF_SIZE,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL};
        if (vkCreateBuffer(dev, &bci, NULL, &bufs[b]) != VK_SUCCESS) die("vkCreateBuffer", -1);
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, bufs[b], &mr);
        VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, mr.size, 0};
        // host-visible memory type
        VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        for (uint32_t t = 0; t < mp.memoryTypeCount; t++) {
            if ((mp.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
                (mp.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) &&
                (mr.memoryTypeBits & (1u << t))) { mai.memoryTypeIndex = t; break; }
        }
        if (vkAllocateMemory(dev, &mai, NULL, &mems[b]) != VK_SUCCESS) die("vkAllocateMemory", -1);
        vkBindBufferMemory(dev, bufs[b], mems[b], 0);
        void *p; vkMapMemory(dev, mems[b], 0, BUF_SIZE, 0, &p);
        memset(p, 0, BUF_SIZE);
        if (b == 0 && qin) memcpy(p, qin, qLen < BUF_SIZE ? qLen : BUF_SIZE);
        if (b == 1 && kin) memcpy(p, kin, kLen < BUF_SIZE ? kLen : BUF_SIZE);
        if (b == 2 && vin) memcpy(p, vin, vLen < BUF_SIZE ? vLen : BUF_SIZE);
        if (b == 5 && canary)   /* binding 5 = O */
            for (size_t o = 0; o + 4 <= BUF_SIZE; o += 4)
                *(uint32_t *)((char *)p + o) = 0xDEADBEEFu;
        vkUnmapMemory(dev, mems[b]);
    }

    // ---- descriptors ----
    VkDescriptorSetLayoutBinding b[NBUF];
    for (int i = 0; i < NBUF; i++) {
        b[i].binding = i; b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1; b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        b[i].pImmutableSamplers = NULL;
    }
    VkDescriptorSetLayoutCreateInfo dsli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, NBUF, b};
    VkDescriptorSetLayout dsl;
    if (vkCreateDescriptorSetLayout(dev, &dsli, NULL, &dsl) != VK_SUCCESS) die("dsl", -1);

    VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
    VkPipelineLayoutCreateInfo plci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &dsl, 1, &pcr};
    VkPipelineLayout pl;
    if (vkCreatePipelineLayout(dev, &plci, NULL, &pl) != VK_SUCCESS) die("pl", -1);

    size_t spvLen = 0;
    unsigned char *spv = read_file(spvPath, &spvLen);
    if (spvLen % 4) { fprintf(stderr, "spv not word aligned\n"); return 1; }
    VkShaderModuleCreateInfo smci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, spvLen, (const uint32_t *)spv};
    VkShaderModule sm;
    if (vkCreateShaderModule(dev, &smci, NULL, &sm) != VK_SUCCESS) die("vkCreateShaderModule", -1);

    VkPipelineShaderStageCreateInfo stageInfo = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", &specInfo};
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rssci = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    if (reqSubgroup) {
        rssci.requiredSubgroupSize = reqSubgroup;
        stageInfo.pNext = &rssci;
    }
    VkComputePipelineCreateInfo cpci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL,
        0, stageInfo, pl, VK_NULL_HANDLE, -1};
    VkPipeline pipeline;
    if (vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipeline) != VK_SUCCESS)
        die("vkCreateComputePipelines (spec constants rejected?)", -1);

    VkDescriptorPoolCreateInfo dpci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 1, NBUF,
        (VkDescriptorPoolSize[]){VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NBUF}};
    VkDescriptorPool dpool;
    if (vkCreateDescriptorPool(dev, &dpci, NULL, &dpool) != VK_SUCCESS) die("dpool", -1);
    VkDescriptorSetAllocateInfo dsai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, dpool, 1, &dsl};
    VkDescriptorSet ds;
    if (vkAllocateDescriptorSets(dev, &dsai, &ds) != VK_SUCCESS) die("ds", -1);
    VkDescriptorBufferInfo dbi[NBUF];
    VkWriteDescriptorSet wds[NBUF];
    for (int i = 0; i < NBUF; i++) {
        dbi[i].buffer = bufs[i]; dbi[i].offset = 0; dbi[i].range = BUF_SIZE;
        wds[i] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds, i, 0, 1,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &dbi[i], NULL};
    }
    vkUpdateDescriptorSets(dev, NBUF, wds, 0, NULL);

    // ---- record + dispatch ----
    VkCommandPoolCreateInfo cpci2 = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL, 0, qfi};
    VkCommandPool cpool;
    if (vkCreateCommandPool(dev, &cpci2, NULL, &cpool) != VK_SUCCESS) die("cpool", -1);
    VkCommandBufferAllocateInfo cbai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL,
        cpool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cb;
    if (vkAllocateCommandBuffers(dev, &cbai, &cb) != VK_SUCCESS) die("cb", -1);

    VkCommandBufferBeginInfo begin = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL};
    vkBeginCommandBuffer(cb, &begin);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 128, push);
    vkCmdDispatch(cb, dx, dy, dz);
    vkEndCommandBuffer(cb);

    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &cb, 0, NULL};

    /* read back after each of nRepeat dispatches; report whether any iteration
       differed from the first (flaky = async/ordering race) and, with --canary,
       which O-buffer words outside the first 1024 bytes got written (OOB). */
    unsigned char *first = malloc(dumpBytes); int flaky = 0; int nDirty = 0;
    for (int it = 0; it < nRepeat; ++it) {
        if (vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) die("submit", -1);
        if (vkQueueWaitIdle(queue) != VK_SUCCESS) die("waitIdle", -1);
        void *op; vkMapMemory(dev, mems[5], 0, BUF_SIZE, 0, &op);   /* binding 5 = O */
        unsigned char *ob = (unsigned char *)op;
        if (it == 0) { memcpy(first, ob, dumpBytes); }
        else if (memcmp(first, ob, dumpBytes) != 0) flaky = 1;
        if (canary && it == 0) {
            nDirty = 0;
            for (size_t o = canaryFrom; o + 4 <= BUF_SIZE; o += 4)
                if (*(uint32_t *)(ob + o) != 0xDEADBEEFu) nDirty++;
        }
        if (it == 0) {
            FILE *of = fopen(outPath, "wb");
            if (!of) { fprintf(stderr, "cannot write %s\n", outPath); return 1; }
            fwrite(ob, 1, dumpBytes, of);
            fclose(of);
            printf("DUMP_BYTES=%zu CANARY_FROM=%zu CANARY_DIRTY_BEYOND=%d\n", dumpBytes, canaryFrom, nDirty);
        }
        vkUnmapMemory(dev, mems[5]);
    }
    printf("REPEAT=%d FLAKY=%d\n", nRepeat, flaky);
    void *op; vkMapMemory(dev, mems[5], 0, BUF_SIZE, 0, &op);
    unsigned char *ob = (unsigned char *)op;
    printf("RESULT device=\"%s\" id=%04x:%04x driver=%s o0f32=%.9g o0bits=0x%08x ",
           chosen.deviceName, chosen.deviceID >> 16, chosen.deviceID & 0xffff,
           "n/a", ((float *)ob)[0], ((uint32_t *)ob)[0]);
    printf("o0_16f32=");
    for (int i = 0; i < 16; i++) printf("%s%.9g", i ? "," : "", ((float *)ob)[i]);
    printf("\n");
    vkUnmapMemory(dev, mems[5]);
    return 0;
}
