(function () {
  const $ = (id) => document.getElementById(id);
  let bridge = window.AstrBotPluginView || null;
  let stepMin = 1, stepMax = 50;
  let guidMin = 1, guidMax = 20;
  let currentModel = '';
  let selectedTestLoras = [];
  let selectedModel = null;
  let browsingLoras = false;
  let catalogScope = null;
  let catalogPage = 1;
  let catalogQuery = '';
  let catalogRequest = 0;
  let modelVersions = [];
  const discoveredVersions = new Map();
  const DRAFT_FIELDS = {
    prompt: 'prompt', negative_prompt: 'negative', size: 'size',
    steps: 'steps', guidance: 'guidance', seed: 'seed',
  };
  let workbenchReady = false;
  let draftRevision = 0;
  let lastResultId = null;
  let lastResultSummary = '';
  let workbenchJob = null;
  let workbenchPoll = null;
  let activeTab = 'test';
  let bridgeReady = false;
  let historyPage = 1;
  let historyPages = 1;
  let historyLoading = false;
  let historyDetailRequest = 0;
  let providerRows = [];
  let defaultProvider = 'modelscope';
  let providerProtocols = {};
  let providerLimit = 8;
  let activeProtocol = 'modelscope';
  let activeProvider = null;

  let sizePresets = [];

  // ── Tab 切换 ────────────────────────────────────────
  const TAB_STORAGE_KEY = 'astrbot_plugin_modelscope_image_active_tab';

  function showTab(name) {
    activeTab = name;
    document.querySelectorAll('.tab').forEach((t) => {
      t.classList.toggle('active', t.dataset.tab === name);
    });
    document.querySelectorAll('.panel').forEach((p) => {
      p.classList.toggle('active', p.dataset.panel === name);
    });
    try { localStorage.setItem(TAB_STORAGE_KEY, name); } catch (_) {}
    if (name === 'history' && bridgeReady) loadHistory(historyPage);
  }

  function unwrap(resp) {
    if (resp && resp.status === 'ok' && Object.prototype.hasOwnProperty.call(resp, 'data')) {
      return resp.data;
    }
    if (resp && resp.status === 'error') {
      throw new Error(resp.message || '请求失败');
    }
    return resp || {};
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => (
      { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
    ));
  }

  function setMeta(el, msg, kind) {
    const node = $(el);
    node.textContent = msg;
    node.className = 'meta' + (kind ? ' ' + kind : '');
  }

  const historySources = { workbench: '工作台', command: '聊天命令 /mdi', tool: 'LLM 工具' };
  const historyDate = new Intl.DateTimeFormat('zh-CN', { dateStyle: 'medium', timeStyle: 'short' });

  function historyStatus(id, message, kind = '') {
    setMeta(id, message, kind);
    $(id).hidden = !message;
  }

  function renderHistory(items) {
    const cards = items.map((item) => {
      const card = document.createElement('button');
      card.type = 'button';
      card.className = 'history-card';
      card.setAttribute('aria-haspopup', 'dialog');
      const thumbnail = document.createElement('img');
      thumbnail.alt = '';
      thumbnail.loading = 'lazy';
      thumbnail.src = 'data:image/webp;base64,' + item.thumbnail_b64;
      const caption = document.createElement('span');
      const time = document.createElement('strong');
      time.textContent = historyDate.format(item.created_at);
      const info = document.createElement('small');
      info.textContent = [historySources[item.source], item.size].filter(Boolean).join(' · ');
      caption.append(time, info);
      card.append(thumbnail, caption);
      card.addEventListener('click', () => openHistoryDetail(item.id));
      return card;
    });
    $('history_grid').replaceChildren(...cards);
  }

  function updateHistoryControls() {
    $('history_refresh').disabled = historyLoading;
    $('history_prev').disabled = historyLoading || historyPage <= 1;
    $('history_next').disabled = historyLoading || historyPage >= historyPages;
  }

  async function loadHistory(page) {
    if (historyLoading) return;
    historyLoading = true;
    updateHistoryControls();
    historyStatus('history_status', '正在读取图片历史…', 'busy');
    try {
      const data = unwrap(await bridge.apiGet('page/history', { page }));
      renderHistory(data.items);
      historyPage = data.page;
      historyPages = data.pages;
      $('history_page').textContent = `第 ${historyPage} / ${historyPages} 页 · 共 ${data.total} 张`;
      $('history_pages').hidden = data.total === 0;
      historyStatus('history_status', data.total ? '' : '暂无历史图片。');
    } catch (error) {
      historyStatus('history_status', '读取图片历史失败：' + (error.message || '请重试'), 'err');
    } finally {
      historyLoading = false;
      updateHistoryControls();
    }
  }

  function renderHistoryDetail(data) {
    const params = data.params;
    const loras = (params.loras || []).map((id) => {
      const weight = params.lora_weights?.[id];
      return weight == null ? id : `${id}（权重 ${weight}）`;
    });
    const fields = [
      ['生成时间', historyDate.format(data.created_at)],
      ['来源', historySources[data.source]],
      ['绘图接口', params.provider],
      ['协议', params.protocol],
      ['模型', params.model],
      ['绘图工具模型', params.image_model],
      ['尺寸', params.size],
      ['请求尺寸或比例', params.requested_size],
      ['采样步数', params.steps],
      ['引导系数（CFG）', params.guidance],
      ['随机种子', params.seed],
      ['LoRA', params.loras ? loras.join('\n') : undefined],
      ['正向提示词', data.prompt],
      ['负向提示词', params.negative_prompt],
    ];
    const terms = fields.filter(([label, value]) => value !== undefined ||
      ['生成时间', '来源', '模型', '尺寸', '正向提示词'].includes(label)).flatMap(([label, value]) => {
      const term = document.createElement('dt');
      const description = document.createElement('dd');
      term.textContent = label;
      description.textContent = value == null || value === '' ? '无' : value;
      return [term, description];
    });
    $('history_params').replaceChildren(...terms);
    const source = 'data:' + data.mime + ';base64,' + data.image_b64;
    $('history_image').src = source;
    const download = $('history_download');
    const extension = data.mime === 'image/jpeg' ? 'jpg' : data.mime === 'image/webp' ? 'webp' : 'png';
    download.href = source;
    download.download = 'modelscope-' + data.id + '.' + extension;
    $('history_detail').hidden = false;
  }

  async function openHistoryDetail(id) {
    const dialog = $('history_dialog');
    const current = ++historyDetailRequest;
    $('history_detail').hidden = true;
    historyStatus('history_detail_status', '正在读取图片详情…', 'busy');
    dialog.showModal();
    try {
      const data = unwrap(await bridge.apiGet('page/history/detail', { id }));
      if (!dialog.open || current !== historyDetailRequest) return;
      renderHistoryDetail(data);
      historyStatus('history_detail_status', '');
    } catch (error) {
      if (!dialog.open || current !== historyDetailRequest) return;
      historyStatus('history_detail_status', error.message || '读取图片详情失败。', 'err');
    }
  }

  function modelElement(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text) element.textContent = text;
    return element;
  }

  function addModelCover(container, model) {
    if (!model.cover_url) return;
    const cover = modelElement('img', 'model-cover');
    cover.alt = '';
    cover.loading = 'lazy';
    cover.referrerPolicy = 'no-referrer';
    cover.addEventListener('error', () => cover.remove(), { once: true });
    cover.src = model.cover_url;
    container.append(cover);
  }

  function renderModelSelection() {
    const summary = $('model_selected');
    summary.replaceChildren();
    $('model_confirm').disabled = !selectedModel || (
      browsingLoras && (!catalogScope || loraEntries.length >= loraMaxEntries)
    );
    if (!selectedModel) {
      summary.append(modelElement('p', '', browsingLoras ? '点击卡片选择要添加的 LoRA。' : '点击卡片选择一个绘图模型。'));
      return;
    }
    const picked = modelElement('div', 'model-picked');
    addModelCover(picked, selectedModel);
    const details = document.createElement('div');
    details.append(modelElement('strong', '', selectedModel.name || selectedModel.model_id));
    if (selectedModel.name && selectedModel.name !== selectedModel.model_id) {
      details.append(modelElement('p', '', selectedModel.model_id));
    }
    if (selectedModel.version_name) {
      details.append(modelElement('p', 'model-picked-version', selectedModel.version_name));
    }
    picked.append(details);
    summary.append(picked);
  }

  function renderModelCards(models) {
    const grid = $('model_grid');
    grid.replaceChildren();
    for (const model of models) {
      if (selectedModel?.model_id === model.model_id) selectedModel = model;
      const card = modelElement('button', 'model-card');
      card.type = 'button';
      card.title = model.model_id;
      card.disabled = browsingLoras && loraIsListed(model.model_id);
      card.setAttribute('aria-pressed', String(selectedModel?.model_id === model.model_id));
      addModelCover(card, model);
      const tags = modelElement('span', 'model-card-top');
      tags.append(modelElement('span', 'model-card-tag', browsingLoras ? 'LoRA' : 'Checkpoint'));
      if (model.version_name) tags.append(modelElement('span', 'model-card-tag', model.version_name));
      if (card.disabled) tags.append(modelElement('span', 'model-card-tag', '已在白名单'));
      const text = modelElement('span', 'model-card-text');
      text.append(
        modelElement('span', 'model-card-name', model.name),
        modelElement('span', 'model-card-id', model.model_id),
      );
      card.append(tags, text);
      card.addEventListener('click', () => {
        grid.querySelector('[aria-pressed="true"]')?.setAttribute('aria-pressed', 'false');
        card.setAttribute('aria-pressed', 'true');
        selectedModel = model;
        renderModelSelection();
      });
      grid.append(card);
    }
    renderModelSelection();
  }

  function renderModelVersions() {
    const select = $('model_version');
    const selected = select.value;
    const groups = new Map();
    const options = new Set();
    select.replaceChildren(new Option('全部版本', ''));
    for (const item of [...modelVersions, ...discoveredVersions.values()]) {
      if (!item.version || options.has(item.version)) continue;
      options.add(item.version);
      const label = item.family_name || item.version_name;
      if (!groups.has(label)) {
        const group = document.createElement('optgroup');
        group.label = label;
        groups.set(label, group);
        select.append(group);
      }
      groups.get(label).append(new Option(item.version_name, item.version));
    }
    select.value = options.has(selected) ? selected : '';
  }

  async function loadModelVersions() {
    if (modelVersions.length) return;
    try {
      const data = unwrap(await bridge.apiGet('page/models/versions', {}));
      modelVersions = data.versions || [];
      renderModelVersions();
    } catch (_) {
      // 版本接口不可用时仍可按已浏览的模型版本筛选。
    }
  }

  async function loadModelPage(page) {
    const request = ++catalogRequest;
    const isCurrent = () => request === catalogRequest && $('model_picker').open;
    catalogPage = page;
    $('model_page').textContent = '第 ' + page + ' 页';
    $('model_prev').disabled = true;
    $('model_next').disabled = true;
    $('model_results').scrollTop = 0;
    $('model_grid').replaceChildren();
    setMeta('model_status', browsingLoras ? '正在加载 LoRA…' : '正在加载模型…');
    try {
      const route = browsingLoras ? 'page/loras/search' : 'page/models';
      const params = { query: catalogQuery, page };
      if (!browsingLoras) params.version = $('model_version').value;
      const data = unwrap(await bridge.apiPost(route, params));
      if (!isCurrent()) return;
      const models = data.items || [];
      if (browsingLoras) {
        if (catalogScope && catalogScope.model_id !== data.scope.model_id) selectedModel = null;
        catalogScope = data.scope;
        const labels = [catalogScope.model_id, catalogScope.family_name, catalogScope.version_name];
        $('model_scope').textContent = '跟随绘图模型 ' + [...new Set(labels.filter(Boolean))].join(' · ');
      } else {
        for (const model of models) {
          if (model.version) discoveredVersions.set(model.version, model);
        }
        renderModelVersions();
      }
      renderModelCards(models);
      $('model_next').disabled = !data.has_more;
      const type = browsingLoras ? '同系列 LoRA' : '文生图模型';
      const empty = data.has_more ? '本页没有匹配的' + type + '，可继续翻页。' : '没有匹配的' + type + '。';
      setMeta('model_status', models.length ? '' : empty);
    } catch (e) {
      if (isCurrent()) setMeta('model_status', e.message, 'err');
    } finally {
      if (isCurrent()) $('model_prev').disabled = page <= 1;
    }
  }

  function openModelPicker(isLora) {
    browsingLoras = isLora;
    catalogScope = null;
    const identifier = $('c_model').value.trim();
    selectedModel = !isLora && identifier ? { model_id: identifier } : null;
    $('model_title').textContent = isLora ? '选择 LoRA' : '选择绘图模型';
    $('model_type').textContent = isLora ? 'LoRA' : 'Checkpoint';
    $('model_version').hidden = isLora;
    $('model_scope').hidden = !isLora;
    $('model_scope').textContent = isLora && currentModel ? '跟随绘图模型 ' + currentModel : '';
    $('model_help').textContent = !isLora ? '完成后，还需在配置页保存。'
      : loraEntries.length >= loraMaxEntries ? '白名单已满，最多 ' + loraMaxEntries + ' 条。'
      : '完成后加入列表，再保存白名单。';
    catalogQuery = '';
    $('model_query').value = '';
    $('model_version').value = '';
    renderModelSelection();
    $('model_picker').showModal();
    if (!isLora) loadModelVersions();
    loadModelPage(1);
  }

  function renderSizeChips() {
    const box = $('size_chips');
    box.innerHTML = '';
    sizePresets.forEach((p) => {
      const b = document.createElement('button');
      b.type = 'button';
      const selected = ($('size').value || $('size').placeholder) === p.value;
      b.className = 'chip' + (selected ? ' on' : '');
      b.setAttribute('aria-pressed', String(selected));
      b.textContent = p.label + ' · ' + p.value.replace('x', '×');
      b.onclick = () => {
        $('size').value = p.value;
        renderSizeChips();
        saveWorkbenchDraft();
      };
      box.appendChild(b);
    });
  }

  // ── 配置 ────────────────────────────────────────────
  function syncProviderSelect() {
    const select = $('provider_default');
    select.replaceChildren(...providerRows.map((row) => {
      const option = document.createElement('option');
      option.value = row.id;
      option.textContent = row.name || '未命名接口';
      return option;
    }));
    select.value = defaultProvider;
  }

  function bindProviderModels(fields, profile) {
    const fetch = fields.querySelector('[data-fetch-models]');
    const more = fields.querySelector('[data-more-models]');
    const results = fields.querySelector('[data-model-results]');
    const select = fields.querySelector('[data-model-options]');
    const status = fields.querySelector('[data-model-status]');
    const input = fields.querySelector('[data-field="model"]');
    const models = new Map();
    let request = 0;
    let nextPage = '';

    function report(message, error = false) {
      status.textContent = message;
      status.hidden = !message;
      status.classList.toggle('err', error);
    }

    function reset() {
      request += 1;
      nextPage = '';
      models.clear();
      select.replaceChildren();
      results.hidden = true;
      more.hidden = true;
      more.disabled = false;
      fetch.hidden = profile.models_path === 'manual';
      fetch.disabled = false;
      report('');
    }

    async function load(pageToken) {
      if (!profile.api_url.trim()) {
        report('请先填写 API 基础地址。', true);
        return;
      }
      if (!pageToken) reset();
      const sequence = ++request;
      fetch.disabled = more.disabled = true;
      report('正在获取模型…');
      try {
        const data = unwrap(await bridge.apiPost('page/providers/models', {
          id: profile.id,
          api_url: profile.api_url.trim(),
          protocol: profile.protocol,
          models_path: profile.models_path,
          api_key: profile.api_key.trim(),
          page_token: pageToken,
        }));
        if (sequence !== request || !fields.isConnected) return;
        for (const item of data.items) models.set(item.id, item.label);
        const placeholder = new Option('请选择模型', '');
        placeholder.disabled = true;
        select.replaceChildren(placeholder, ...Array.from(models).sort(
          ([left], [right]) => left.localeCompare(right),
        ).map(([id, label]) => new Option(label && label !== id ? label + ' · ' + id : id, id)));
        select.value = models.has(input.value) ? input.value : '';
        nextPage = data.next_page_token === pageToken ? '' : data.next_page_token;
        results.hidden = models.size === 0;
        more.hidden = !nextPage;
        report(models.size ? '' : '暂无模型，可手动填写模型 ID。');
      } catch (error) {
        if (sequence === request) report(error.message || '获取模型失败，可手动填写模型 ID。', true);
      } finally {
        if (sequence === request) fetch.disabled = more.disabled = false;
      }
    }

    fetch.addEventListener('click', () => load(''));
    more.addEventListener('click', () => load(nextPage));
    select.addEventListener('change', () => {
      input.value = profile.model = select.value;
    });
    input.addEventListener('input', () => { select.value = models.has(input.value) ? input.value : ''; });
    reset();
    return reset;
  }

  function renderProviders() {
    syncProviderSelect();
    const rows = providerRows.map((profile, index) => {
      const row = $('provider_template').content.firstElementChild.cloneNode(true);
      const legacy = profile.id === 'modelscope';
      const title = row.querySelector('[data-provider-name]');
      const setTitle = () => { title.textContent = profile.name || '未命名接口'; };
      setTitle();
      const fields = row.querySelector('[data-provider-fields]');
      fields.hidden = legacy;
      if (!legacy) {
        const modelsPath = fields.querySelector('[data-field="models_path"]');
        const suggestedPath = () => profile.protocol === 'gemini' ? '/v1beta/models' : '/v1/models';
        profile.models_path ||= suggestedPath();
        const resetModels = bindProviderModels(fields, profile);
        const protocol = fields.querySelector('[data-field="protocol"]');
        for (const [id, label] of Object.entries(providerProtocols)) {
          const option = document.createElement('option');
          option.value = id;
          option.textContent = label;
          protocol.appendChild(option);
        }
        const size = fields.querySelector('[data-field="size"]');
        const syncFields = () => {
          fields.querySelector('[data-size-field]').hidden = profile.protocol === 'chat_completions';
          fields.querySelector('[data-image-model]').hidden = profile.protocol !== 'responses';
          fields.querySelector('[data-size-label]').textContent = profile.protocol === 'gemini' ? '默认比例（可选）' : '默认尺寸（可选）';
          size.placeholder = profile.protocol === 'gemini' ? '1:1 / 16:9' : '1024x1024 / auto';
        };
        for (const input of fields.querySelectorAll('[data-field]')) {
          const key = input.dataset.field;
          input.value = profile[key] || '';
          if (key === 'api_key') input.placeholder = profile.saved ? '已配置，留空不改' : '请输入 API Key';
          input.addEventListener('input', () => {
            const previous = profile[key];
            profile[key] = input.value;
            if (key === 'name') { setTitle(); syncProviderSelect(); }
            if (key === 'protocol') {
              const previousPath = previous === 'gemini' ? '/v1beta/models' : '/v1/models';
              if (profile.models_path === previousPath) {
                modelsPath.value = profile.models_path = suggestedPath();
              }
              profile.size = '';
              size.value = '';
              syncFields();
            }
            if (['api_url', 'api_key', 'protocol', 'models_path'].includes(key)) resetModels();
          });
        }
        syncFields();
      }
      for (const button of row.querySelectorAll('[data-move]')) {
        const target = index + Number(button.dataset.move);
        button.disabled = target < 0 || target >= providerRows.length;
        button.addEventListener('click', () => {
          [providerRows[index], providerRows[target]] = [providerRows[target], providerRows[index]];
          renderProviders();
        });
      }
      const remove = row.querySelector('[data-remove]');
      remove.hidden = legacy;
      remove.addEventListener('click', () => {
        providerRows.splice(index, 1);
        if (defaultProvider === profile.id) defaultProvider = 'modelscope';
        renderProviders();
      });
      return row;
    });
    $('provider_list').replaceChildren(...rows);
    $('provider_add').disabled = providerRows.length > providerLimit;
  }

  function addProvider() {
    const id = 'provider-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 8);
    providerRows.push({ id, name: '新接口', protocol: 'images', api_url: '', model: '', api_key: '', size: '', image_model: '' });
    renderProviders();
  }

  function syncActiveProvider(effective) {
    const previous = activeProvider;
    activeProvider = effective.provider || null;
    activeProtocol = activeProvider?.protocol || 'modelscope';
    const isModelscope = activeProtocol === 'modelscope';
    for (const field of document.querySelectorAll('[data-modelscope-option]')) field.hidden = !isModelscope;
    $('draw_options').hidden = activeProtocol === 'chat_completions';
    $('draw_size_label').textContent = activeProtocol === 'gemini' ? '图片比例' : '生成图片尺寸';
    if (previous && activeProvider && previous.id !== activeProvider.id) $('size').value = '';
    if (activeProvider) $('test_model').textContent = activeProvider.name + ' · ' + activeProvider.model;
    if (!isModelscope) {
      const ratios = ['1:1', '2:3', '3:2', '3:4', '4:3', '4:5', '5:4', '9:16', '16:9', '21:9'];
      const sizes = activeProtocol === 'gemini' ? ratios : ['auto', '1024x1024', '1024x1536', '1536x1024'];
      sizePresets = sizes.map((value) => ({ value, label: value }));
      $('size').placeholder = activeProvider.size || (activeProtocol === 'gemini' ? '自动比例' : '自动尺寸');
      $('size_hint').textContent = '留空使用接口默认值';
    }
  }

  async function loadConfig() {
    try {
      const c = unwrap(await bridge.apiGet('page/config', {}));
      $('c_api_url').value = c.api_url || '';
      $('c_api_key').value = '';
      $('c_api_key').placeholder = c.has_key
        ? ('已配置 ' + (c.api_key_masked || '') + '，留空不改')
        : '还没配置，请填写';
      $('c_model').value = c.model || '';
      $('c_size').value = c.size || '';
      $('c_steps_range').value = c.steps_range || '';
      $('c_size_range').value = c.size_range || '';
      $('c_guidance_range').value = c.guidance_range || '';
      $('c_timeout').value = c.timeout_seconds ?? 280;
      $('c_show_params').checked = !!c.show_params;
      $('c_preset').value = c.model_preset || '';
      $('c_negative').value = c.default_negative_prompt || '';
      if (Array.isArray(c.provider_profiles)) {
        providerProtocols = c.provider_protocols || {};
        providerLimit = c.provider_limit || 8;
        providerRows = c.provider_profiles.map((profile) => ({ ...profile, saved: true, api_key: '' }));
        providerRows.splice(c.modelscope_position ?? providerRows.length, 0, { id: 'modelscope', name: '魔搭社区' });
        defaultProvider = c.default_provider || 'modelscope';
        renderProviders();
        $('provider_default').disabled = false;
      }
      $('save').disabled = false;

      const eff = c.effective || {};
      setCurrentModel(eff.model || c.model || '');
      renderTestLoraChips();
      if (Array.isArray(eff.step_range) && eff.step_range.length === 2) {
        stepMin = eff.step_range[0];
        stepMax = eff.step_range[1];
      }
      $('steps').min = stepMin;
      $('steps').max = stepMax;
      $('steps_hint').textContent = '（' + stepMin + '~' + stepMax + '）';

      if (Array.isArray(eff.guidance_range) && eff.guidance_range.length === 2) {
        guidMin = eff.guidance_range[0];
        guidMax = eff.guidance_range[1];
      }
      $('guidance').min = guidMin;
      $('guidance').max = guidMax;
      $('guidance_hint').textContent = '（' + guidMin + '~' + guidMax + '）';

      const defaultSize = eff.preset_size || eff.default_size || '832x1216';
      $('size').placeholder = defaultSize;
      sizePresets = eff.size_presets || [];
      const sizeRange = Array.isArray(eff.size_range) ? ' · 单边 ' + eff.size_range.join('–') + ' px' : '';
      $('size_hint').textContent = '留空使用配置尺寸 ' + defaultSize + sizeRange;
      $('steps').placeholder = eff.preset_steps ?? 8;
      $('guidance').placeholder = eff.preset_guidance ?? 1;
      $('negative').placeholder = eff.negative_prompt || '留空使用配置中的默认负向提示词';
      syncActiveProvider(eff);
      renderSizeChips();
      syncParameterSliders();
    } catch (e) {
      setMeta('cfg_meta', '读配置失败：' + e.message, 'err');
    }
  }

  async function saveConfig() {
    const btn = $('save');
    btn.disabled = true;
    setMeta('cfg_meta', '保存中…');
    try {
      const body = {
        api_url: $('c_api_url').value.trim(),
        model: $('c_model').value.trim(),
        size: $('c_size').value.trim(),
        steps_range: $('c_steps_range').value.trim(),
        size_range: $('c_size_range').value.trim(),
        guidance_range: $('c_guidance_range').value.trim(),
        model_preset: $('c_preset').value,
        default_negative_prompt: $('c_negative').value.trim(),
        timeout_seconds: Number($('c_timeout').value),
        show_params: $('c_show_params').checked,
      };
      const key = $('c_api_key').value.trim();
      if (key) body.api_key = key;
      if (providerRows.length) {
        body.provider_profiles = providerRows.filter((row) => row.id !== 'modelscope').map(({ saved, ...row }) => row);
        body.default_provider = defaultProvider;
        body.modelscope_position = providerRows.findIndex((row) => row.id === 'modelscope');
      }

      const r = unwrap(await bridge.apiPost('page/config', body));
      setMeta('cfg_meta', '已保存：' + (r.saved || []).join('、') + ' · 立即生效', 'ok');
      await loadConfig();
    } catch (e) {
      setMeta('cfg_meta', '保存失败：' + e.message, 'err');
    } finally {
      btn.disabled = false;
    }
  }


  // ── LoRA 管理 ────────────────────────────────────────
  let loraEntries = [];
  let savedLoraEntries = [];
  let loraMaxEntries = 10;

  function setCurrentModel(model) {
    currentModel = model;
    $('lora_model').textContent = model || '（未知）';
    $('test_model').textContent = activeProvider ? activeProvider.name + ' · ' + activeProvider.model : model || '（未知）';
  }

  function setLoraEntries(entries) {
    savedLoraEntries = entries || [];
    loraEntries = savedLoraEntries.map((entry) => ({ ...entry }));
    renderLoras();
    renderTestLoraChips();
  }

  function loraIsListed(identifier) {
    const id = identifier.toLowerCase();
    return loraEntries.some((entry) => String(entry.model_id || '').trim().toLowerCase() === id);
  }

  function setLoraMeta(msg, kind) {
    const el = $('lora_meta');
    el.textContent = msg;
    el.className = 'meta' + (kind ? ' ' + kind : '');
  }

  async function loadLoras() {
    try {
      const d = unwrap(await bridge.apiGet('page/loras', {}));
      loraMaxEntries = d.max_entries || loraMaxEntries;
      setCurrentModel(d.model || '');
      setLoraEntries(d.entries);
      setLoraMeta(
        '单次最多叠加 ' + d.max_per_call + ' 个｜白名单上限 ' + loraMaxEntries + ' 条',
        ''
      );
    } catch (e) {
      setLoraMeta('读取失败：' + e.message, 'err');
    }
  }

  function renderLoras() {
    const box = $('lora_list');
    if (!loraEntries.length) {
      box.innerHTML = '<div class="hint-inline">白名单为空。AI 将完全看不到 LoRA 参数，等价于不使用。</div>';
      return;
    }
    box.innerHTML = loraEntries.map((e) => `
      <div class="lora-row">
        <input type="checkbox" ${e.enabled ? 'checked' : ''} data-field="enabled" title="启用/停用">
        <input class="lora-f" value="${escapeHtml(e.alias || '')}" data-field="alias" title="风格短名">
        <input class="lora-f lora-id" value="${escapeHtml(e.model_id || '')}" data-field="model_id" title="Model-Id">
        <input type="number" class="lora-f-num" step="0.05" min="0.05" max="1" value="${escapeHtml(String(e.default_weight ?? 1))}" data-field="default_weight" title="默认权重">
        <input class="lora-f" value="${escapeHtml(e.note || '')}" data-field="note" placeholder="备注">
        <button type="button" class="ghost">删</button>
      </div>`).join('');

    box.querySelectorAll('.lora-row').forEach((row, index) => {
      const entry = loraEntries[index];
      for (const input of row.querySelectorAll('[data-field]')) {
        input.addEventListener('change', () => {
          let value = input.value;
          if (input.type === 'checkbox') value = input.checked;
          else if (input.type === 'number') value = Number(value);
          entry[input.dataset.field] = value;
        });
      }
      row.querySelector('button').addEventListener('click', () => {
        loraEntries.splice(index, 1);
        renderLoras();
      });
    });
  }

  // 试画区的 LoRA 选择：只给「启用 + 匹配当前模型」的白名单条目，
  // 和实际出图时 select_loras() 的筛选逻辑保持一致，避免选了也不生效。
  function renderTestLoraChips() {
    const box = $('test_lora_chips');
    const hint = $('test_lora_hint');
    const usable = savedLoraEntries.filter((e) => e.enabled && e.base_model === currentModel);
    selectedTestLoras = selectedTestLoras.filter((a) => usable.some((e) => e.alias === a));

    if (!usable.length) {
      box.innerHTML = '<span class="hint-inline">当前模型没有可用的 LoRA，去「LoRA 白名单」页签添加</span>';
      hint.textContent = '';
      return;
    }
    hint.textContent = '最多选 3 个，不选则不用（已选 ' + selectedTestLoras.length + '/3）';
    box.innerHTML = '';
    usable.forEach((e) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'chip' + (selectedTestLoras.includes(e.alias) ? ' on' : '');
      b.setAttribute('aria-pressed', String(selectedTestLoras.includes(e.alias)));
      b.textContent = e.alias;
      b.title = e.note || e.model_id;
      b.onclick = () => {
        const idx = selectedTestLoras.indexOf(e.alias);
        if (idx >= 0) {
          selectedTestLoras.splice(idx, 1);
        } else if (selectedTestLoras.length >= 3) {
          setMeta('meta', '最多同时选 3 个 LoRA', 'err');
          return;
        } else {
          selectedTestLoras.push(e.alias);
        }
        renderTestLoraChips();
        saveWorkbenchDraft();
      };
      box.appendChild(b);
    });
  }

  async function saveLoras() {
    try {
      const d = unwrap(await bridge.apiPost('page/loras', { entries: loraEntries }));
      setLoraEntries(d.entries);
      setLoraMeta('已保存 ' + loraEntries.length + ' 条，AI 绘图工具描述已同步刷新', 'ok');
    } catch (e) {
      setLoraMeta('保存失败：' + e.message, 'err');
    }
  }

  async function addLora() {
    const id = $('lora_id').value.trim();
    const alias = $('lora_alias').value.trim();
    if (!id || !alias) { setLoraMeta('Model-Id 和风格短名都要填', 'err'); return; }
    loraEntries.push({
      model_id: id,
      alias: alias,
      base_model: '',
      default_weight: Number($('lora_weight').value || 1),
      note: $('lora_note').value.trim(),
      enabled: true,
    });
    $('lora_id').value = '';
    $('lora_alias').value = '';
    $('lora_note').value = '';
    renderLoras();
    setLoraMeta('已加入列表，记得点「保存」', '');
  }

  function addCatalogLora(model, baseModel) {
    const name = Array.from(String(model.name || '').trim() || model.model_id.split('/').pop());
    const used = new Set(loraEntries.map((entry) => String(entry.alias || '').trim().toLowerCase()));
    used.add(model.model_id.toLowerCase());
    let alias = name.slice(0, 16).join('');
    for (let number = 2; used.has(alias.toLowerCase()); number++) {
      const suffix = ' ' + number;
      alias = name.slice(0, 16 - suffix.length).join('') + suffix;
    }
    loraEntries.push({
      model_id: model.model_id,
      alias,
      base_model: baseModel,
      default_weight: 1,
      note: '',
      enabled: true,
    });
    renderLoras();
    setLoraMeta('已加入列表，记得点「保存」', '');
  }

  // ── 专业生图 ─────────────────────────────────────────
  function updatePromptCounts() {
    for (const id of ['prompt', 'negative']) {
      const input = $(id);
      $(id + '_count').textContent = Array.from(input.value).length + ' / ' + input.maxLength;
    }
  }

  function syncParameterSliders() {
    for (const id of ['steps', 'guidance']) {
      const input = $(id);
      const slider = $(id + '_slider');
      slider.min = input.min;
      slider.max = input.max;
      slider.value = input.value || input.placeholder;
    }
  }

  function readWorkbenchDraft() {
    const draft = { loras: [...selectedTestLoras] };
    for (const [key, id] of Object.entries(DRAFT_FIELDS)) draft[key] = $(id).value;
    return draft;
  }

  function nextDraftRevision() {
    draftRevision = Math.max(draftRevision + 1, Date.now() * 1000);
    return draftRevision;
  }

  async function saveWorkbenchDraft() {
    if (!workbenchReady) return;
    const revision = nextDraftRevision();
    try {
      unwrap(await bridge.apiPost('page/workbench', { revision, draft: readWorkbenchDraft() }));
      if (revision === draftRevision) $('draft_status').textContent = '';
    } catch (e) {
      if (revision === draftRevision) $('draft_status').textContent = '草稿保存失败，可继续编辑重试。';
    }
  }

  function renderWorkbenchResult(data) {
    lastResultId = data.id;
    const mime = data.mime || 'image/png';
    const source = 'data:' + mime + ';base64,' + data.image_b64;
    $('preview').src = source;
    $('preview').classList.remove('hidden');
    $('preview_empty').hidden = true;
    const download = $('download_image');
    const extension = mime === 'image/jpeg' ? 'jpg' : mime === 'image/webp' ? 'webp' : 'png';
    download.href = source;
    download.download = 'modelscope-' + data.id + '.' + extension;
    download.classList.remove('hidden');

    const params = data.params || {};
    const lines = [
      [params.provider, params.model].filter(Boolean).join(' · '),
      [params.size, params.steps != null ? params.steps + ' 步' : '',
        params.guidance != null ? 'CFG ' + params.guidance : '',
        params.seed != null ? 'Seed ' + params.seed : ''].filter(Boolean).join(' · '),
      params.loras?.length ? 'LoRA ' + params.loras.join(' + ') : '',
    ];
    $('params').textContent = lines.filter(Boolean).join('\n');
    $('params').classList.remove('hidden');
    lastResultSummary = '完成 · ' + (data.bytes / 1024).toFixed(0) + ' KB · ' +
      (data.elapsed_ms / 1000).toFixed(1) + ' 秒';
  }

  function renderWorkbenchState(data) {
    if (data.result && data.result.id !== lastResultId) renderWorkbenchResult(data.result);
    const previous = workbenchJob;
    workbenchJob = data.job;
    const running = workbenchJob?.status === 'running';
    $('go').disabled = !workbenchReady || running;
    $('go').textContent = running ? '生成中…' : '开始生图';
    clearTimeout(workbenchPoll);
    if (running) {
      const seconds = Math.max(0, Math.floor(Date.now() / 1000 - workbenchJob.started_at));
      setMeta('meta', '后台生成中 · 已等待 ' + seconds + ' 秒', 'busy');
      workbenchPoll = setTimeout(refreshWorkbench, 1500);
    } else if (workbenchJob?.status === 'failed') {
      setMeta('meta', '出图失败：' + workbenchJob.message, 'err');
    } else if (!workbenchJob && previous?.status === 'running') {
      setMeta('meta', '找不到之前的出图任务，请重新开始。', 'err');
    } else {
      setMeta('meta', lastResultSummary, lastResultSummary ? 'ok' : '');
    }
  }

  async function refreshWorkbench() {
    try {
      const data = unwrap(await bridge.apiGet('page/workbench', { result_id: lastResultId }));
      renderWorkbenchState(data);
    } catch (e) {
      setMeta('meta', '暂时无法读取出图进度，正在重试…', 'busy');
      workbenchPoll = setTimeout(refreshWorkbench, 3000);
    }
  }

  async function restoreWorkbench() {
    let data;
    try {
      data = unwrap(await bridge.apiGet('page/workbench', {}));
      draftRevision = data.revision || 0;
      const draft = data.draft || {};
      for (const [key, id] of Object.entries(DRAFT_FIELDS)) {
        if (typeof draft[key] === 'string') $(id).value = draft[key];
      }
      selectedTestLoras = Array.isArray(draft.loras) ? draft.loras : [];
    } catch (e) {
      $('draft_status').textContent = '恢复工作台失败：' + e.message;
    }
    updatePromptCounts();
    syncParameterSliders();
    renderSizeChips();
    renderTestLoraChips();
    for (const id of ['prompt_fields', 'option_fields', 'lora_fields']) $(id).disabled = false;
    workbenchReady = true;
    renderWorkbenchState(data || {});
  }

  async function generate() {
    if ($('go').disabled) return;
    const draft = readWorkbenchDraft();
    if (!draft.prompt.trim()) {
      setMeta('meta', '请先填写正向提示词。', 'err');
      $('prompt').focus();
      return;
    }

    $('go').disabled = true;
    $('go').textContent = '提交中…';
    setMeta('meta', '正在提交出图任务…', 'busy');
    const revision = nextDraftRevision();
    try {
      const data = unwrap(await bridge.apiPost('page/workbench', { draft, revision, generate: true }));
      $('draft_status').textContent = '';
      renderWorkbenchState(data);
      if (data.job?.status === 'succeeded') await refreshWorkbench();
    } catch (e) {
      try {
        const data = unwrap(await bridge.apiGet('page/workbench', { result_id: lastResultId }));
        if (data.job?.status === 'running' || data.job?.id === revision) {
          renderWorkbenchState(data);
          return;
        }
      } catch (_) {}
      setMeta('meta', '提交失败：' + e.message, 'err');
      $('go').disabled = false;
      $('go').textContent = '开始生图';
    }
  }

  function bindWorkbenchFields() {
    for (const id of Object.values(DRAFT_FIELDS)) {
      $(id).addEventListener('input', () => {
        updatePromptCounts();
        syncParameterSliders();
        if (id === 'size') renderSizeChips();
        saveWorkbenchDraft();
      });
    }
    for (const id of ['steps', 'guidance']) {
      const slider = $(id + '_slider');
      slider.addEventListener('input', () => { $(id).value = slider.value; });
      slider.addEventListener('change', saveWorkbenchDraft);
    }
    $('random_seed').addEventListener('click', () => {
      $('seed').value = '-1';
      saveWorkbenchDraft();
    });
    $('go').addEventListener('click', generate);
    $('prompt_fields').addEventListener('keydown', (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        e.preventDefault();
        generate();
      }
    });
  }

  // ── 启动 ────────────────────────────────────────────
  function waitBridge(timeoutMs) {
    const pick = () => window.AstrBotPluginView || null;
    const now = pick();
    if (now) return Promise.resolve(now);
    return new Promise((resolve) => {
      const started = Date.now();
      const t = setInterval(() => {
        const found = pick();
        if (found || Date.now() - started >= timeoutMs) {
          clearInterval(t);
          resolve(found);
        }
      }, 60);
    });
  }

  async function boot() {
    renderSizeChips();

    document.querySelectorAll('.tab').forEach((t) => {
      t.addEventListener('click', () => showTab(t.dataset.tab));
    });
    let initialTab = 'test';
    try { initialTab = localStorage.getItem(TAB_STORAGE_KEY) || 'test'; } catch (_) {}
    if (!document.querySelector('.panel[data-panel="' + initialTab + '"]')) initialTab = 'test';
    showTab(initialTab);

    $('save').addEventListener('click', saveConfig);
    $('provider_add').addEventListener('click', addProvider);
    $('provider_default').addEventListener('change', () => { defaultProvider = $('provider_default').value; });
    $('history_refresh').addEventListener('click', () => loadHistory(historyPage));
    $('history_prev').addEventListener('click', () => loadHistory(historyPage - 1));
    $('history_next').addEventListener('click', () => loadHistory(historyPage + 1));
    $('history_close').addEventListener('click', () => $('history_dialog').close());
    $('history_dialog').addEventListener('close', () => {
      if ($('history_dialog').open) return;
      $('history_image').removeAttribute('src');
      $('history_download').removeAttribute('href');
    });
    $('model_open').addEventListener('click', () => openModelPicker(false));
    $('lora_search').addEventListener('click', () => openModelPicker(true));
    $('model_search').addEventListener('submit', (event) => {
      event.preventDefault();
      catalogQuery = $('model_query').value.trim();
      loadModelPage(1);
    });
    $('model_version').addEventListener('change', () => {
      catalogQuery = $('model_query').value.trim();
      loadModelPage(1);
    });
    $('model_prev').addEventListener('click', () => loadModelPage(catalogPage - 1));
    $('model_next').addEventListener('click', () => loadModelPage(catalogPage + 1));
    $('model_picker').addEventListener('keydown', (event) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        $('model_picker').close();
      }
    });
    for (const id of ['model_close', 'model_cancel']) {
      $(id).addEventListener('click', () => $('model_picker').close());
    }
    $('model_confirm').addEventListener('click', () => {
      if (!selectedModel) return;
      if (browsingLoras) {
        if (!catalogScope || loraEntries.length >= loraMaxEntries || loraIsListed(selectedModel.model_id)) return;
        addCatalogLora(selectedModel, catalogScope.model_id);
      } else {
        $('c_model').value = selectedModel.model_id;
      }
      $('model_picker').close();
    });
    bindWorkbenchFields();
    $('lora_save').addEventListener('click', saveLoras);
    $('lora_add').addEventListener('click', addLora);

    bridge = bridge || (await waitBridge(4000));
    if (!bridge) {
      setMeta('cfg_meta', 'Bridge 未注入：请从 AstrBot 插件的「页面」入口打开本页', 'err');
      historyStatus('history_status', '请从 AstrBot 插件详情页打开工作台。', 'err');
      return;
    }
    try {
      await bridge.ready();
    } catch (error) {
      setMeta('cfg_meta', '视图初始化失败：' + (error.message || '无法连接 AstrBot'), 'err');
      historyStatus('history_status', '无法连接 AstrBot。', 'err');
      return;
    }
    bridgeReady = true;
    if (activeTab === 'history') loadHistory(historyPage);
    await Promise.all([loadConfig(), loadLoras()]);
    $('model_open').disabled = false;
    $('lora_search').disabled = false;
    await restoreWorkbench();
  }

  boot();
})();
