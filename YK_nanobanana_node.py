import torch
import requests
import time
import json
from PIL import Image
from io import BytesIO
import numpy as np


class KIENanoBananaProNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "请输入你的 KIE API Key (sk-xxxxxx)"
                }),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "aspect_ratio": (["1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9", "auto"],),
                "resolution": (["1K", "2K", "4K"],),
                "output_format": (["png", "jpg"],),
                "poll_interval_sec": ("INT", {"default": 3, "min": 1, "max": 30}),
                "max_wait_sec": ("INT", {"default": 180, "min": 10, "max": 900}),
            },
            "optional": {
                "image_input_1": ("IMAGE",),
                "image_input_2": ("IMAGE",),
                "image_input_3": ("IMAGE",),
                "image_input_4": ("IMAGE",),
                "image_input_5": ("IMAGE",),
                "image_input_6": ("IMAGE",),
                "image_input_7": ("IMAGE",),
                "image_input_8": ("IMAGE",),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "generate"
    CATEGORY = "YK-影客AI/Generative AI"
    DESCRIPTION = "由 YK-影客AI 提供支持的 Nano Banana Pro 图像生成节点。支持多图参考，需输入 KIE API Key。"

    def _get_headers(self, api_key):
        return {"Authorization": f"Bearer {api_key}"}

    def _get_json_headers(self, api_key):
        return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def _upload_single_image(self, image_tensor, api_key):
        img_np = (image_tensor[0].cpu().numpy() * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_np, mode="RGB")
        buffer = BytesIO()
        pil_img.save(buffer, format="PNG")
        buffer.seek(0)

        files = {'file': ('ref.png', buffer, 'image/png')}
        data = {'uploadPath': 'comfyui/uploads'}

        upload_url = "https://kieai.redpandaai.co/api/file-stream-upload"
        headers = self._get_headers(api_key)

        resp = requests.post(upload_url, headers=headers, files=files, data=data, timeout=60)
        if resp.status_code != 200:
            raise RuntimeError(f"上传失败 ({resp.status_code})：{resp.text}")

        result = resp.json()
        if not result.get("success"):
            raise RuntimeError(f"上传错误：{result.get('msg', '未知错误')}")
        return result["data"]["downloadUrl"]

    def _convert_to_download_url(self, original_url, api_key):
        payload = {"url": original_url}
        download_api = "https://api.kie.ai/api/v1/common/download-url"
        headers = self._get_json_headers(api_key)

        resp = requests.post(download_api, json=payload, headers=headers, timeout=10)
        if resp.status_code != 200:
            raise RuntimeError(f"转换下载链接失败 ({resp.status_code})：{resp.text}")

        result = resp.json()
        if result.get("code") != 200:
            msg = result.get("msg", "未知错误")
            raise RuntimeError(f"下载链接转换失败：{msg}")
        return result["data"]

    def _create_task(self, prompt, aspect_ratio, resolution, output_format, image_urls, api_key):
        payload = {
            "model": "nano-banana-pro",
            "input": {
                "prompt": prompt[:10000],
                "image_input": image_urls,
                "aspect_ratio": aspect_ratio,
                "resolution": resolution,
                "output_format": output_format
            }
        }
        create_url = "https://api.kie.ai/api/v1/jobs/createTask"
        headers = self._get_json_headers(api_key)

        resp = requests.post(create_url, json=payload, headers=headers, timeout=30)
        if resp.status_code != 200:
            raise RuntimeError(f"创建任务失败：{resp.text}")
        result = resp.json()
        if result.get("code") != 200:
            raise RuntimeError(f"API 错误：{result.get('msg', '未知错误')}")
        return result["data"]["taskId"]

    def _poll_task(self, task_id, poll_interval_sec, max_wait_sec, api_key):
        start = time.time()
        base_url = "https://api.kie.ai"
        headers = self._get_headers(api_key)

        while time.time() - start < max_wait_sec:
            try:
                resp = requests.get(
                    f"{base_url}/api/v1/jobs/recordInfo",
                    headers=headers,
                    params={"taskId": task_id},
                    timeout=10
                )
                if resp.status_code == 200:
                    data = resp.json().get("data", {})
                    state = data.get("state")
                    if state == "success":
                        result_json = data.get("resultJson", "{}")
                        urls = json.loads(result_json).get("resultUrls", [])
                        if urls:
                            download_url = self._convert_to_download_url(urls[0], api_key)
                            return download_url
                    elif state == "fail":
                        raise RuntimeError(f"任务失败：{data.get('failMsg', '未知原因')}")
            except Exception as e:
                print(f"[YK-影客AI] 轮询警告: {e}")
            time.sleep(poll_interval_sec)
        raise TimeoutError("任务超时，请增加最大等待时间")

    def _download_to_tensor(self, downloadable_url):
        resp = requests.get(downloadable_url, timeout=30)
        resp.raise_for_status()
        pil = Image.open(BytesIO(resp.content)).convert("RGB")
        np_img = np.array(pil).astype(np.float32) / 255.0
        return torch.from_numpy(np_img)[None,]

    def generate(self, api_key, prompt, aspect_ratio, resolution, output_format, poll_interval_sec, max_wait_sec, **kwargs):
        if not api_key.strip():
            raise ValueError("❌ 请在节点中输入有效的 KIE API Key！")
        if not prompt.strip():
            raise ValueError("❌ 提示词不能为空！")

        # 收集参考图（最多8张）
        image_tensors = []
        for i in range(1, 9):
            img = kwargs.get(f"image_input_{i}")
            if img is not None:
                image_tensors.append(img)

        image_urls = []
        if image_tensors:
            print(f"[YK-影客AI] 正在上传 {len(image_tensors)} 张参考图...")
            for t in image_tensors:
                url = self._upload_single_image(t, api_key)
                image_urls.append(url)

        print("[YK-影客AI] 正在创建生成任务...")
        task_id = self._create_task(prompt, aspect_ratio, resolution, output_format, image_urls, api_key)

        print(f"[YK-影客AI] 任务ID: {task_id}，开始轮询结果...")
        downloadable_url = self._poll_task(task_id, poll_interval_sec, max_wait_sec, api_key)

        print("[YK-影客AI] 下载并转换图像为 Tensor...")
        tensor = self._download_to_tensor(downloadable_url)
        return (tensor,)


# ========== 节点注册 ==========
NODE_CLASS_MAPPINGS = {"KIENanoBananaProNode": KIENanoBananaProNode}
NODE_DISPLAY_NAME_MAPPINGS = {"KIENanoBananaProNode": "YK-影客AI Nano Banana Pro 🍌"}