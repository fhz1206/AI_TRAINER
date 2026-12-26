// check.js —— 由模板 check.html 的内联脚本迁出（保持原执行顺序）
        // 全局状态（editor-enhance.js 通过 window 读取）
        let currentFramework = 'image';
        let selectedTestDataPath = null;
        let isRunning = false;
        window.currentFramework = currentFramework;
        window.isRunning = isRunning;
        function syncFrameworkGlobals() { window.currentFramework = currentFramework; }

        // 测试代码模板已迁移至本地 test_templates/ 目录，经 /api/test_template/<name> 按需加载。
        // 此处仅保留 head_mode 的内置兜底文本（接口不可用时仍可离线填充）。
        const _templateCache = {};      // 已拉取的模板缓存
        const _templatePending = {};    // 进行中的请求去重
        const codeTemplates = {};       // 兼容旧引用点：加载结果会回写到此处

        async function loadCodeTemplate(name) {
            if (_templateCache[name]) return _templateCache[name];
            if (!_templatePending[name]) {
                _templatePending[name] = fetch(`/api/test_template/${name}`)
                    .then(r => r.json())
                    .then(d => {
                        if (d.status !== 'success') throw new Error(d.message || '模板加载失败');
                        _templateCache[name] = d.code;
                        codeTemplates[name] = d.code;   // 回写，兼容旧引用
                        return d.code;
                    })
                    .finally(() => { delete _templatePending[name]; });
            }
            return _templatePending[name];
        }

        function fallbackTemplate(name) {
            return _builtinFallbacks[name] ||
                '# 模板加载失败，请刷新页面重试；或直接手动编写测试代码\n';
        }

        // 按框架名把模板填入编辑器（失败时回退内置兜底并提示）
        async function applyCodeTemplate(name) {
            const editor = document.getElementById('testCode');
            try {
                editor.value = await loadCodeTemplate(name);
            } catch (e) {
                console.error('模板加载失败:', e);
                editor.value = fallbackTemplate(name);
            }
            refreshEditor();
            // 模板切换后重置编辑历史与状态栏
            if (window.EditorEnhance) {
                if (window.EditorEnhance.setValue) window.EditorEnhance.setValue(editor.value);
            }
        }

        // head_mode 内置兜底（完整检测代码，可直接离线运行）
        const _builtinFallbacks = {
            head_mode: `# 手部关键点检测（官方Tasks API标准写法，上传图片直接运行）
import cv2
import numpy as np
import base64
import mediapipe as mp

# -------------------------- 初始化内置模型（自动加载，无需修改） --------------------------
print("正在加载内置手部检测模型...")
try:
    if '_global_hand_models' not in globals() or _global_hand_models is None:
        _global_hand_models = _init_hand_models()
    detector = _global_hand_models
    if detector is None:
        raise RuntimeError("模型初始化返回空值")
    print("✅ 模型加载完成")
except Exception as e:
    raise RuntimeError(f"模型加载失败：{str(e)}")

# -------------------------- 手部检测逻辑（官方Tasks API标准调用） --------------------------
img_path = test_data_path
print(f"正在读取测试图片：{img_path}")
img = cv2.imread(img_path)
if img is None:
    raise ValueError(f"无法读取图片：{img_path}，请检查文件是否损坏")
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
h, w = img.shape[:2]

# 执行手部检测
print("正在检测手部关键点...")
if detector is None:
    raise RuntimeError("手部检测模型未成功加载，请检查后端环境")
mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
results = detector.detect(mp_image)

# 处理检测结果
if not results.hand_landmarks:
    print("❌ 未检测到手部，请上传清晰的手部照片（正面、背景简洁、手部无遮挡）")
    _hand_detection_result = {
        'error': '未检测到手部',
        'message': '未检测到手部，请上传清晰的手部照片（正面、背景简洁、手部无遮挡）'
    }
else:
    # 提取21个关键点，转像素坐标
    hand_landmarks = results.hand_landmarks[0]
    keypoints = []
    for lm in hand_landmarks:
        x = int(lm.x * w)
        y = int(lm.y * h)
        conf = 1.0
        keypoints.append([x, y, conf])
    keypoints = np.array(keypoints, dtype=np.float32)

    # 关键点名称
    keypoint_names = ["手腕", "大拇指根部", "大拇指第一关节", "大拇指第二关节", "大拇指指尖",
                      "食指根部", "食指第一关节", "食指第二关节", "食指指尖",
                      "中指根部", "中指第一关节", "中指第二关节", "中指指尖",
                      "无名指根部", "无名指第一关节", "无名指第二关节", "无名指指尖",
                      "小指根部", "小指第一关节", "小指第二关节", "小指指尖"]

    print("\\n=== 手部关键点检测结果 ===")
    keypoint_list = []
    for idx, (x, y, conf) in enumerate(keypoints):
        print(f"关键点{idx}（{keypoint_names[idx]}）：x={int(x)}, y={int(y)}, 置信度={float(conf):.4f}")
        keypoint_list.append({
            'id': idx,
            'name': keypoint_names[idx],
            'x': int(x),
            'y': int(y),
            # 🛠️ 修复：转成原生float，确保JSON能序列化
            'confidence': float(conf)
        })

    # 生成基础标注图
    basic_img = img_rgb.copy()
    for idx, (x, y, conf) in enumerate(keypoints):
        if conf > 0.5:
            cv2.circle(basic_img, (int(x), int(y)), 5, (0, 255, 0), -1)
            cv2.putText(basic_img, str(idx), (int(x)+10, int(y)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)
    _, basic_buffer = cv2.imencode('.jpg', cv2.cvtColor(basic_img, cv2.COLOR_RGB2BGR))
    basic_base64 = base64.b64encode(basic_buffer).decode('utf-8')

    # 生成彩色骨架图
    HAND_CONNECTIONS = [
        (0,1),(1,2),(2,3),(3,4), (0,5),(5,6),(6,7),(7,8),
        (0,9),(9,10),(10,11),(11,12), (0,13),(13,14),(14,15),(15,16),
        (0,17),(17,18),(18,19),(19,20), (5,9),(9,13),(13,17)
    ]
    CONNECTION_COLORS = {
        (0,1):(255,165,0), (1,2):(255,165,0), (2,3):(255,165,0), (3,4):(255,165,0),
        (0,5):(0,255,0), (5,6):(0,255,0), (6,7):(0,255,0), (7,8):(0,255,0),
        (0,9):(0,0,255), (9,10):(0,0,255), (10,11):(0,0,255), (11,12):(0,0,255),
        (0,13):(128,0,128), (13,14):(128,0,128), (14,15):(128,0,128), (15,16):(128,0,128),
        (0,17):(255,0,0), (17,18):(255,0,0), (18,19):(255,0,0), (19,20):(255,0,0),
        (5,9):(255,255,0), (9,13):(255,255,0), (13,17):(255,255,0)
    }
    skeleton_img = img_rgb.copy()
    for conn in HAND_CONNECTIONS:
        s_idx, e_idx = conn
        s_pt = keypoints[s_idx]
        e_pt = keypoints[e_idx]
        if s_pt[2] > 0.5 and e_pt[2] > 0.5:
            color = CONNECTION_COLORS.get(conn, (255,255,255))
            cv2.line(skeleton_img, (int(s_pt[0]), int(s_pt[1])), (int(e_pt[0]), int(e_pt[1])), color, 3)
    for idx, (x, y, conf) in enumerate(keypoints):
        if conf > 0.5:
            cv2.circle(skeleton_img, (int(x), int(y)), 6, (0,255,255), -1)
            cv2.putText(skeleton_img, str(idx), (int(x)+10, int(y)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)
    _, skeleton_buffer = cv2.imencode('.jpg', cv2.cvtColor(skeleton_img, cv2.COLOR_RGB2BGR))
    skeleton_base64 = base64.b64encode(skeleton_buffer).decode('utf-8')

    _hand_detection_result = {
        'keypoints': keypoint_list,
        'basic_image': f"data:image/jpeg;base64,{basic_base64}",
        'skeleton_image': f"data:image/jpeg;base64,{skeleton_base64}",
        'message': '检测成功'
    }
    print(f"\\n✅ 检测完成，共识别到{len(keypoint_list)}个关键点")`
        };

        // ==================== 语法高亮引擎 ====================
        const PY_KW = ['import','from','def','class','if','elif','else','for','while','try','except','finally','with','as','return','yield','raise','pass','break','continue','and','or','not','in','is','True','False','None','global','nonlocal','lambda','assert','del','exit'];
        const PY_BI = ['print','range','len','int','str','float','list','dict','set','tuple','type','isinstance','hasattr','getattr','setattr','sorted','enumerate','zip','map','filter','open','super','abs','max','min','sum','round','format','input','iter','next','any','all','reversed','slice'];

        function escH(t){return t.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}

        function hlLine(line){
            let r='',i=0;
            while(i<line.length){
                if(line[i]==='#'){r+='<span class="hl-comment">'+escH(line.slice(i))+'</span>';return r;}
                if((line[i]==='"'&&line[i+1]==='"'&&line[i+2]==='"')||(line[i]==="'"&&line[i+1]==="'"&&line[i+2]==="'")){
                    let q=line[i]==='"'?'"""':"'''",end=line.indexOf(q,i+3);
                    if(end!==-1){r+='<span class="hl-string">'+escH(line.slice(i,end+3))+'</span>';i=end+3;}
                    else{r+='<span class="hl-string">'+escH(line.slice(i))+'</span>';return r;}
                    continue;
                }
                if(line[i]==='"'||line[i]==="'"){
                    let q=line[i],j=i+1;
                    while(j<line.length&&line[j]!==q){if(line[j]==='\\\\')j++;j++;}
                    r+='<span class="hl-string">'+escH(line.slice(i,j+1))+'</span>';i=j+1;continue;
                }
                if(line[i]==='f'&&(line[i+1]==='"'||line[i+1]==="'")){
                    let q=line[i+1],j=i+2;
                    while(j<line.length&&line[j]!==q){if(line[j]==='\\\\')j++;j++;}
                    r+='<span class="hl-string">f</span><span class="hl-string">'+escH(line.slice(i+1,j+1))+'</span>';i=j+1;continue;
                }
                if(line[i]==='@'&&(i===0||/\\s/.test(line[i-1]))){
                    let j=i+1;while(j<line.length&&/[a-zA-Z0-9_.]/.test(line[j]))j++;
                    r+='<span class="hl-decorator">'+escH(line.slice(i,j))+'</span>';i=j;continue;
                }
                if(/[a-zA-Z_]/.test(line[i])){
                    let j=i;while(j<line.length&&/[a-zA-Z0-9_]/.test(line[j]))j++;
                    let w=line.slice(i,j);
                    if(w==='self')r+='<span class="hl-self">'+w+'</span>';
                    else if(PY_KW.includes(w))r+='<span class="hl-keyword">'+w+'</span>';
                    else if(PY_BI.includes(w))r+='<span class="hl-builtin">'+w+'</span>';
                    else if(j<line.length&&line[j]==='(')r+='<span class="hl-funcall">'+escH(w)+'</span>';
                    else r+=escH(w);
                    i=j;continue;
                }
                if(/[0-9]/.test(line[i])){
                    let j=i;while(j<line.length&&/[0-9.eExXoObBaAfF_]/.test(line[j]))j++;
                    r+='<span class="hl-number">'+escH(line.slice(i,j))+'</span>';i=j;continue;
                }
                if('+-*/%=<>!&|^~'.includes(line[i])){r+='<span class="hl-operator">'+escH(line[i])+'</span>';i++;continue;}
                r+=escH(line[i]);i++;
            }
            return r;
        }

        var NL=String.fromCharCode(10);
        function hlPy(code){return code.split(NL).map(function(l){return hlLine(l)}).join(NL);}

        function updateLineNumbers(){
            var ed=document.getElementById('testCode'),ln=document.getElementById('lineNumbers');
            var n=ed.value.split(NL).length,nums=[];
            for(var i=1;i<=n;i++)nums.push(i);
            ln.innerHTML=nums.join('<br>');
        }

        function updateHighlight(){
            var ed=document.getElementById('testCode'),hl=document.getElementById('highlightLayer');
            hl.innerHTML=hlPy(ed.value);
        }

        function syncScroll(){
            var ed=document.getElementById('testCode');
            document.getElementById('lineNumbers').scrollTop=ed.scrollTop;
            document.getElementById('highlightLayer').scrollTop=ed.scrollTop;
            document.getElementById('highlightLayer').scrollLeft=ed.scrollLeft;
        }

        function refreshEditor(){updateLineNumbers();updateHighlight();}
        window.refreshEditor = refreshEditor;

        // ---------- 查找高亮层（由 editor-enhance.js 驱动） ----------
        window.clearFindHighlights = function(){
            var hl=document.getElementById('highlightLayer');
            if(hl) hl.dataset.find='';
        };
        window.renderFindHighlights = function(ranges){
            // 在 textarea 旁用一个浮层文本镜像不够准确，这里用原生选区 + 计数提示（避免破坏高亮层）
            var count=document.getElementById('findCount');
            if(count && ranges && ranges.length){ count.dataset.total=ranges.length; }
        };
        window.setErrorLine = function(line){
            var ln=document.getElementById('lineNumbers');
            if(!ln) return;
            ln.querySelectorAll('.line-err').forEach(function(el){el.classList.remove('line-err');});
            if(line && line>0){
                var nums=ln.innerHTML.split('<br>');
                if(nums[line-1]!==undefined){ nums[line-1]='<span class="line-err">'+nums[line-1]+'</span>'; ln.innerHTML=nums.join('<br>'); }
            }
        };

        // 页面初始化（等DOM加载完成后再执行，避免元素为null）
        document.addEventListener('DOMContentLoaded', () => {
            // 扩大页面宽度以适配代码编辑器
            const wrapper = document.querySelector('.app-wrapper');
            if (wrapper) wrapper.style.maxWidth = '1400px';
            // 设置默认代码（从本地 test_templates/ 按需加载）
            applyCodeTemplate(currentFramework);
            // 加载模型列表
            loadModels();
            // 绑定上传事件
            bindUploadEvents();
            // 绑定代码编辑器事件
            bindCodeEditor();
            // 初始化上传提示和卡片显示状态
            updateUploadTip();
            // 初始化上传卡片显示状态
            if (currentFramework === 'text') {
                document.getElementById('testUploadCard').style.display = 'none';
            }
        });

        // 框架切换逻辑
        function onFrameworkChange() {
            currentFramework = document.getElementById('frameworkSelect').value;
            syncFrameworkGlobals();
            // 切换代码模板（按需加载，失败回退内置兜底）
            applyCodeTemplate(currentFramework);
            // 切换上传提示和卡片显示状态
            updateUploadTip();
            // head_mode下模型选择自动禁用，显示内置模型（大小由接口动态返回）
            const modelSelect = document.getElementById('modelSelect');
            if (currentFramework === 'head_mode') {
                modelSelect.disabled = true; // 禁用选择，避免用户修改
                loadModels(); // 拉取内置模型的动态信息（实际文件大小）
            } else {
                modelSelect.disabled = false;
                loadModels(); // 原有image/text框架加载用户模型
            }
            // 清空已选测试数据
            selectedTestDataPath = null;
            document.getElementById('selectedTestFile').innerHTML = '';
            document.getElementById('testFileBadge').textContent = '未上传';
        }

        // 更新上传提示（同时控制上传卡片显示隐藏）
        function updateUploadTip() {
            const tip = document.getElementById('testUploadTip');
            const small = document.getElementById('testUploadSmall');
            const uploadCard = document.getElementById('testUploadCard');
            const TIPS = {
                image: {
                    html: '<strong>📋 图片测试数据集要求</strong><br>仅支持.zip格式，顶层子文件夹为类别，每个子文件夹内放测试图片，结构同训练数据集',
                    small: '仅支持 .zip 格式，最大500MB', show: true,
                },
                image_vit: {
                    html: '<strong>📋 ViT 测试数据集要求</strong><br>与CNN相同：仅支持.zip格式，顶层子文件夹为类别，每个子文件夹内放测试图片',
                    small: '仅支持 .zip 格式，最大500MB', show: true,
                },
                text_cls: {
                    html: '<strong>📋 语言分类测试数据集要求</strong><br>仅支持.zip格式，顶层子文件夹为类别（至少2个），每个子文件夹内放.txt样本，结构同训练数据集',
                    small: '仅支持 .zip 格式，最大500MB', show: true,
                },
                diffusion: {
                    html: '<strong>🎨 扩散生成测试说明</strong><br>无需上传数据：模型从纯噪声逐步去噪生成图像，结果自动保存到模型目录并在日志中给出路径',
                    small: '扩散生成测试无需上传数据集', show: false,
                },
                diffusion_edit: {
                    html: '<strong>🖌️ 扩散编辑测试说明</strong><br>上传一张图片作为编辑源图（可选；不传则用随机噪声演示）。模型会对其修复/重绘并保存结果',
                    small: '支持 jpg/png/bmp 等图片格式，最大10MB', show: true,
                },
                multimodal: {
                    html: '<strong>🧩 多模态测试说明</strong><br>上传一张图片作为视觉输入（可选），在代码中修改 PROMPT 文本，模型将「看图续写」生成描述',
                    small: '支持 jpg/png/bmp 等图片格式，最大10MB', show: true,
                },
                head_mode: {
                    html: '<strong>📋 手部识别要求</strong><br>请上传单张清晰的手部照片（正面、背景简洁、手部无遮挡），支持jpg/png等常见图片格式',
                    small: '仅支持 jpg/png/bmp 等图片格式，最大10MB', show: true,
                },
            };
            const conf = TIPS[currentFramework] || {
                html: '<strong>📋 文本生成测试说明</strong><br>无需上传数据集，直接输入Prompt即可测试生成效果；如需计算困惑度(PPL)可自行修改测试代码加载本地数据',
                small: '文本生成测试无需上传数据集', show: false,
            };
            tip.innerHTML = conf.html;
            small.textContent = conf.small;
            // 卡片显示用 block（用 flex 会把标题/说明/上传区横向并排，标题被挤成竖排）
            uploadCard.style.display = conf.show ? 'block' : 'none';
        }

        // 加载模型列表
        async function loadModels() {
            const framework = document.getElementById('frameworkSelect').value;
            const select = document.getElementById('modelSelect');
            // head_mode 也走接口：后端返回内置模型条目（含动态读取的实际文件大小）
            try {
                const res = await fetch(`/api/list_user_models?framework=${framework}`);
                const data = await res.json();
                if (data.status === 'success') {
                    if (data.models.length === 0) {
                        select.innerHTML = '<option value="">暂无模型，请先在训练平台训练模型</option>';
                    } else {
                        const TYPE_LABEL = {
                            cnn: 'CNN', vit: 'ViT', text: 'Transformer',
                            text_cls: '语言分类',
                            diffusion: '扩散生成', diffusion_edit: '扩散编辑',
                            multimodal: '多模态', hand: '手部', other: '模型'
                        };
                        select.innerHTML = data.models.map(m =>
                            `<option value="${m.name}">${m.name} (${m.size} | ${TYPE_LABEL[m.type] || m.type})</option>`
                        ).join('');
                    }
                    // 同步可见的"当前模型"信息行（下拉框已在兼容层中隐藏）
                    const info = document.getElementById('modelInfoLine');
                    if (info) {
                        const opt = select.selectedOptions && select.selectedOptions[0];
                        info.textContent = opt ? ('当前模型：' + opt.text) : '';
                    }
                } else {
                    select.innerHTML = '<option value="">加载失败</option>';
                }
            } catch (e) {
                select.innerHTML = '<option value="">加载失败</option>';
                console.error('加载模型列表失败:', e);
            }
        }

        // 绑定上传事件
        function bindUploadEvents() {
            const zone = document.getElementById('testUploadZone');
            const input = document.getElementById('testFileInput');

            // 点击上传
            zone.addEventListener('click', () => input.click());

            // 拖拽上传
            zone.addEventListener('dragover', (e) => {
                e.preventDefault();
                zone.classList.add('drag-over');
            });
            zone.addEventListener('dragleave', () => zone.classList.remove('drag-over'));
            zone.addEventListener('drop', (e) => {
                e.preventDefault();
                zone.classList.remove('drag-over');
                if (e.dataTransfer.files.length > 0) {
                    handleTestFileSelect(e.dataTransfer.files[0]);
                }
            });

            // 文件选择
            input.addEventListener('change', (e) => {
                if (e.target.files.length > 0) {
                    handleTestFileSelect(e.target.files[0]);
                }
            });
        }

        // 处理测试文件选择
        async function handleTestFileSelect(file) {
            // 适配head_mode图片格式校验
            const acceptTypes = currentFramework === 'image' ? ['.zip'] : 
                               currentFramework === 'head_mode' ? ['.jpg', '.jpeg', '.png', '.bmp', '.webp'] : 
                               ['.txt', '.zip'];
            const fileExt = file.name.substring(file.name.lastIndexOf('.')).toLowerCase();
            if (!acceptTypes.includes(fileExt)) {
                showTestError(`仅支持${acceptTypes.join('/')}格式文件`);
                return;
            }

            const formData = new FormData();
            formData.append('file', file);
            formData.append('framework', currentFramework);

            try {
                const res = await fetch('/api/upload_test_data', {
                    method: 'POST',
                    body: formData
                });
                const data = await res.json();
                if (data.status === 'success') {
                    selectedTestDataPath = data.path;
                    document.getElementById('testFileBadge').textContent = `${data.file_count} 个文件`;
                    document.getElementById('selectedTestFile').innerHTML = `
                        <div class="selected-file">
                            <span>📄 ${data.filename}</span>
                            <span class="remove-file" onclick="clearTestFile()">删除</span>
                        </div>
                    `;
                    showTestError('');
                } else {
                    showTestError(data.message || '上传失败');
                }
            } catch (e) {
                showTestError('上传失败: ' + e.message);
            }
        }

        // 删除已选测试文件
        function clearTestFile() {
            selectedTestDataPath = null;
            document.getElementById('testFileInput').value = '';
            document.getElementById('selectedTestFile').innerHTML = '';
            document.getElementById('testFileBadge').textContent = '未上传';
        }

        // 显示上传错误
        function showTestError(msg) {
            const box = document.getElementById('testErrorBox');
            if (msg) {
                box.textContent = '❌ ' + msg;
                box.classList.add('show');
            } else {
                box.classList.remove('show');
            }
        }

        // 代码编辑器事件绑定（Tab+行号+高亮+滚动同步）
        // 说明：键盘快捷键（Tab/撤销/查找/注释/格式化/运行）已统一迁移到 editor-enhance.js，
        // 这里仅保留行号、高亮与滚动同步的基础刷新，避免与增强层重复处理导致 Tab 插入两次。
        function bindCodeEditor() {
            const editor = document.getElementById('testCode');
            editor.addEventListener('input', () => { refreshEditor(); });
            editor.addEventListener('scroll', () => { syncScroll(); });
        }

        // 恢复默认代码模板
        function resetCode() {
            applyCodeTemplate(currentFramework).then(function(){
                if (window.EditorEnhance && window.EditorEnhance.snapshot) window.EditorEnhance.snapshot();
            });
        }

        // 清空结果
        function clearResult() {
            document.getElementById('testResult').innerHTML = '<span class="result-info">👋 请先选择模型、上传测试数据，修改测试代码后点击运行</span>';
            document.getElementById('testStatusBadge').textContent = '等待运行';
            document.getElementById('testStatusBadge').style.background = 'var(--bg-secondary)';
        }

        // 运行测试
        window.runTest = runTest;
        async function runTest() {
            if (isRunning) return;
            
            const modelName = document.getElementById('modelSelect').value;
            const testCode = document.getElementById('testCode').value.trim();

            // 参数校验适配head_mode
            // head_mode下无需选择模型，跳过模型校验
            if (currentFramework !== 'head_mode' && !modelName) {
                alert('请先选择要测试的模型');
                return;
            }
            // image和head_mode需要上传测试数据，text不需要
            if ((currentFramework === 'image' || currentFramework === 'image_vit'
                || currentFramework === 'text_cls' || currentFramework === 'head_mode')
                && !selectedTestDataPath) {
                alert(currentFramework === 'head_mode' ? '请先上传手部照片' : '请先上传测试数据集');
                return;
            }
            // 测试代码非空校验，head_mode下自动填充默认代码（已缓存模板优先，否则用内置兜底）
            if (!testCode) {
                if (currentFramework === 'head_mode') {
                    document.getElementById('testCode').value =
                        _templateCache.head_mode || fallbackTemplate('head_mode');
                } else {
                    alert('测试代码不能为空');
                    return;
                }
            }

            // 锁定按钮
            isRunning = true;
            window.isRunning = true;
            const runBtn = document.getElementById('runBtn');
            runBtn.disabled = true;
            runBtn.textContent = '⏳ 运行中...';
            
            // 更新状态
            const resultArea = document.getElementById('testResult');
            const statusBadge = document.getElementById('testStatusBadge');
            // head_mode下运行提示更友好
            resultArea.innerHTML = currentFramework === 'head_mode' ? 
                '<span class="result-info">🔍 正在检测手部关键点，请稍候...</span>' : 
                '<span class="result-info">🔄 正在运行测试，请稍候...</span>';
            statusBadge.textContent = '运行中';
            statusBadge.style.background = 'var(--accent)';

            try {
                const res = await fetch('/api/run_test', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        framework: currentFramework,
                        model_name: modelName,
                        test_code: document.getElementById('testCode').value,
                        // 文本框架下传空路径即可，后端已做兼容
                        test_data_path: selectedTestDataPath || ''
                    })
                });
                const data = await res.json();

                // 渲染结果
                let resultHtml = '';
                if (data.status === 'success') {
                    resultHtml = `<span class="result-success">✅ 测试成功</span>\n\n`;
                    statusBadge.textContent = '成功';
                    statusBadge.style.background = '#22c55e';
                    var errEl = document.getElementById('lastRunError');
                    if (errEl) errEl.dataset.text = '';
                } else {
                    resultHtml = `<span class="result-error">❌ 测试失败</span>\n`;
                    if (data.error) resultHtml += `<span class="result-error">错误信息:\n${data.error}</span>\n\n`;
                    statusBadge.textContent = '失败';
                    statusBadge.style.background = '#ef4444';
                    // 记录错误文本，供 AI 助手「修复」使用
                    var errCache = document.getElementById('lastRunError');
                    if (errCache) errCache.dataset.text = (data.error || '') + '\n' + (data.output || '');
                    var lineMatch = /第(\d+)行/.exec(data.error || data.message || '');
                    if (lineMatch && window.setErrorLine) window.setErrorLine(parseInt(lineMatch[1], 10));
                }
                if (data.status === 'success' && window.setErrorLine) window.setErrorLine(0);
                
                // 添加输出日志
                resultHtml += `<span class="result-info">---------- 运行日志 ----------</span>\n`;
                resultHtml += data.output || '无输出';
                
                // 添加指标
                if (data.metrics && Object.keys(data.metrics).length > 0) {
                    resultHtml += `\n\n<span class="result-info">---------- 测试指标 ----------</span>\n`;
                    for (const [key, value] of Object.entries(data.metrics)) {
                        resultHtml += `${key}: ${value}\n`;
                    }
                }

                // head_mode专属结果渲染
                if (data.head_mode_result) {
                    // 先显示错误信息（如果有）
                    if (data.head_mode_result.error) {
                        resultHtml += `\n\n<span class="result-error">❌ ${data.head_mode_result.message || data.head_mode_result.error}</span>\n`;
                    }
                    // 有关键点坐标和图片才渲染
                    if (data.head_mode_result.keypoints) {
                        const kps = data.head_mode_result.keypoints;
                        // 关键点坐标表格
                        resultHtml += `\n\n<span class="result-info">---------- 手部关键点坐标 ----------</span>\n`;
                        resultHtml += `<table class="hand-result-table">
                            <tr>
                                <th>关键点ID</th>
                                <th>名称</th>
                                <th>X坐标</th>
                                <th>Y坐标</th>
                                <th>置信度</th>
                            </tr>
                            ${kps.map(kp => `
                            <tr>
                                <td>${kp.id}</td>
                                <td>${kp.name}</td>
                                <td>${kp.x}</td>
                                <td>${kp.y}</td>
                                <td>${(kp.confidence * 100).toFixed(2)}%</td>
                            </tr>
                            `).join('')}
                        </table>\n\n`;
                        // 基础标注图
                        if (data.head_mode_result.basic_image) {
                            resultHtml += `<span class="result-info">---------- 基础关键点标注图 ----------</span>\n`;
                            resultHtml += `<img src="${data.head_mode_result.basic_image}" class="hand-img" alt="基础标注图">\n\n`;
                        }
                        // 彩色骨架图
                        if (data.head_mode_result.skeleton_image) {
                            resultHtml += `<span class="result-info">---------- 彩色手部骨架图 ----------</span>\n`;
                            resultHtml += `<img src="${data.head_mode_result.skeleton_image}" class="hand-img" alt="彩色骨架图">\n\n`;
                        }
                    }
                }
                
                resultArea.innerHTML = resultHtml;
            } catch (e) {
                resultArea.innerHTML = `<span class="result-error">❌ 请求失败: ${e.message}</span>`;
                statusBadge.textContent = '失败';
                statusBadge.style.background = '#ef4444';
            } finally {
                // 解锁按钮
                isRunning = false;
                window.isRunning = false;
                runBtn.disabled = false;
                runBtn.textContent = '▶️ 运行测试';
            }
        }

        // 退出登录（和ITPP.html共用逻辑）
        async function handleLogout() {
            if (!confirm('确定要退出登录吗？')) return;
            try {
                const res = await fetch('/logout', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                        'X-Requested-With': 'XMLHttpRequest'
                    }
                });
                const data = await res.json();
                if (data.status === 'success') {
                    window.location.href = '/login';
                } else {
                    alert('退出失败: ' + data.message);
                }
            } catch (e) {
                alert('退出失败: ' + e.message);
            }
        }

// 框架标签条切换（与训练页同款交互）：实际状态仍由兼容层的 frameworkSelect 驱动
function switchFrameworkTab(fw) {
    document.querySelectorAll('#frameworkTabs .tab-btn').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.fw === fw);
    });
    const sel = document.getElementById('frameworkSelect');
    if (!sel || sel.value === fw) return;
    sel.value = fw;
    onFrameworkChange();   // 复用原有联动：模板切换/上传提示/模型列表
}

// ==================== 代码助手（assistant-widget.js）页面钩子 ====================
// 说明：AI 助手 UI 与请求逻辑已统一到 static/js/assistant-widget.js，
// 本文件只提供「上下文」与「应用答案」两个钩子。
window.AiGetContext = function (page) {
    if (page !== 'test') return {};
    var ed = document.getElementById('testCode');
    var qEl = document.getElementById('aiQuestion');
    var errBox = document.getElementById('lastRunError');
    var fwSel = document.getElementById('frameworkSelect');
    return {
        framework: (fwSel && fwSel.value) || 'image',
        code: ed ? ed.value : '',
        question: qEl ? qEl.value.trim() : '',
        error: (errBox && errBox.dataset.text) ? errBox.dataset.text : ''
    };
};

window.AiApplyCode = function (text, page) {
    if (page !== 'test') return;
    var ed = document.getElementById('testCode');
    if (!ed) return;
    ed.value = text;
    if (ed.focus) ed.focus();
    if (window.refreshEditor) window.refreshEditor();
    if (window.EditorEnhance && window.EditorEnhance.snapshot) window.EditorEnhance.snapshot();
};
