from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


OUT_PATH = r"D:\code\linux\STGlow-UAV\动力学控制流轨迹预测创新周报.docx"


def set_font(run, font_name="Microsoft YaHei"):
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)


def spacing(paragraph, before=0, after=6, line=1.15):
    paragraph.paragraph_format.space_before = Pt(before)
    paragraph.paragraph_format.space_after = Pt(after)
    paragraph.paragraph_format.line_spacing = line


def shade(paragraph, fill):
    p_pr = paragraph._p.get_or_add_pPr()
    shd = p_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        p_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def add_title(doc):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    spacing(p, before=8, after=6)
    r = p.add_run("周报：轨迹预测核心算法创新方向")
    r.bold = True
    r.font.size = Pt(20)
    r.font.color.rgb = RGBColor(31, 78, 121)
    set_font(r)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    spacing(p, after=12)
    r = p.add_run("由坐标生成流改进为动力学控制流")
    r.font.size = Pt(13)
    r.font.color.rgb = RGBColor(89, 89, 89)
    set_font(r)


def add_heading(doc, text, level=1):
    p = doc.add_paragraph()
    spacing(p, before=10 if level == 1 else 5, after=4)
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(15 if level == 1 else 12.5)
    r.font.color.rgb = RGBColor(31, 78, 121) if level == 1 else RGBColor(63, 63, 63)
    set_font(r)


def add_body(doc, text, after=6):
    p = doc.add_paragraph()
    spacing(p, after=after)
    r = p.add_run(text)
    r.font.size = Pt(10.5)
    set_font(r)


def add_bullet(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.45)
    p.paragraph_format.first_line_indent = Cm(-0.2)
    spacing(p, after=4)
    r = p.add_run("• ")
    r.font.size = Pt(10.5)
    set_font(r)
    r = p.add_run(text)
    r.font.size = Pt(10.5)
    set_font(r)


def add_label(doc, label, text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.25)
    spacing(p, after=4)
    r = p.add_run(label + "：")
    r.bold = True
    r.font.size = Pt(10.5)
    set_font(r)
    r = p.add_run(text)
    r.font.size = Pt(10.5)
    set_font(r)


def add_callout(doc, title, body, fill="EAF2F8"):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.15)
    p.paragraph_format.right_indent = Cm(0.15)
    spacing(p, before=5, after=2)
    shade(p, fill)
    r = p.add_run(title)
    r.bold = True
    r.font.size = Pt(11)
    r.font.color.rgb = RGBColor(31, 78, 121)
    set_font(r)

    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.15)
    p.paragraph_format.right_indent = Cm(0.15)
    spacing(p, after=8)
    shade(p, fill)
    r = p.add_run(body)
    r.font.size = Pt(10.5)
    set_font(r)


def build_doc():
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)

    styles = doc.styles
    styles["Normal"].font.name = "Microsoft YaHei"
    styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    styles["Normal"].font.size = Pt(10.5)

    add_title(doc)
    add_label(doc, "汇报人", "待填写")
    add_label(doc, "汇报日期", "2026 年 4 月 27 日")
    add_label(doc, "研究方向", "基于 STGlow 的动态目标多模态轨迹预测算法改进。")
    add_label(doc, "本周重点", "将创新点从外部条件叠加调整为核心生成逻辑改进：把未来坐标生成流改为未来动力学控制量生成流。")

    add_callout(
        doc,
        "核心想法",
        "保留 STGlow 的生成流优势，但改变生成流建模的变量空间。原模型直接学习未来坐标序列分布；改进后让 normalizing flow 学习未来速度增量、加速度或转向变化等控制量分布，再通过显式运动学积分生成未来轨迹。这样不是取消生成流，而是让生成流在更符合目标运动规律的控制空间中建模多模态未来。",
        fill="E2F0D9",
    )

    add_heading(doc, "一、原 STGlow 的优势是什么", 1)
    add_body(
        doc,
        "原 STGlow 的优势在于使用生成流建模未来轨迹分布。相比只输出单条轨迹的回归模型，生成流可以从潜变量中采样多条未来轨迹，表达目标未来运动的不确定性和多模态性。"
    )
    add_bullet(doc, "能够生成多条可能未来轨迹，而不是只给出一个平均结果。")
    add_bullet(doc, "通过可逆流结构学习复杂分布，适合处理动态目标未来行为的不确定性。")
    add_bullet(doc, "保留 best-of-many 或 top-k 预测能力，在多模态轨迹预测任务中具有基础优势。")
    add_body(
        doc,
        "因此，本次创新不是推翻 STGlow，也不是把生成流替换成普通物理模型，而是在保留生成式多模态优势的基础上，改进生成变量的定义。"
    )

    add_heading(doc, "二、为什么仍然需要改进", 1)
    add_body(
        doc,
        "原 STGlow 直接在未来坐标空间中建模，即模型学习的是未来一串位置点的分布。这个做法可以获得较好的 ADE/FDE，但对于动态目标轨迹预测仍存在不足。"
    )
    add_bullet(doc, "坐标点之间的连续性主要依赖数据学习，而不是模型结构保证。预测轨迹可能出现局部抖动、速度突变或加速度突变。")
    add_bullet(doc, "未来坐标序列存在强时间相关性，模型需要额外学习相邻位置之间隐含的运动关系，学习负担较重。")
    add_bullet(doc, "多模态采样时，部分采样轨迹可能位置误差不大，但运动过程不合理，例如突然急转、瞬时加速或轨迹不平滑。")
    add_bullet(doc, "在无人机或移动机器人语义建图场景中，预测结果不仅要接近真实位置，还应满足目标运动规律，方便后续风险判断和地图使用。")
    add_body(
        doc,
        "因此，改进的必要性不在于否定生成流，而在于让生成流建模更合理的变量。动态目标的未来运动本质上不是孤立的位置点，而是由速度、加速度和转向变化连续演化得到的运动过程。"
    )

    add_heading(doc, "三、拟定改进：由坐标流改为动力学控制流", 1)
    add_body(
        doc,
        "原模型建模目标可以理解为：给定历史轨迹，学习未来坐标序列的条件分布。改进后，模型不再直接生成未来坐标，而是学习未来控制量序列的条件分布。控制量可以是速度增量、加速度、转向角速度或航向变化。"
    )
    add_bullet(doc, "原始 STGlow：潜变量经过 flow 反变换后，decoder 直接生成未来位置序列。")
    add_bullet(doc, "改进模型：潜变量经过 flow 反变换后，生成未来控制量序列，再通过运动学积分得到未来位置序列。")
    add_bullet(doc, "训练阶段：由真实未来轨迹差分得到真实控制量，用控制量作为 flow 的建模对象。")
    add_bullet(doc, "推理阶段：从潜变量采样得到多条控制量序列，每条控制量序列积分得到一条未来轨迹。")

    add_heading(doc, "四、改进后的优势在哪里", 1)
    add_heading(doc, "1. 保留生成流的多模态优势", 2)
    add_body(
        doc,
        "改进后仍然使用 normalizing flow 采样潜变量，也仍然可以生成 K 条未来预测。区别只是每个采样分支先生成一段未来控制过程，再由控制过程得到轨迹。因此原 STGlow 的多模态生成能力不会丢失。"
    )
    add_bullet(doc, "原来采样多条坐标轨迹。")
    add_bullet(doc, "现在采样多条控制量序列，再得到多条物理更合理的轨迹。")
    add_bullet(doc, "多模态优势从“生成多种未来位置”提升为“生成多种未来运动过程”。")

    add_heading(doc, "2. 轨迹连续性由结构保证", 2)
    add_body(
        doc,
        "直接生成坐标时，轨迹是否平滑主要依赖训练数据和损失函数。改成控制量生成后，未来位置由上一时刻状态递推得到，轨迹天然具有时间连续性。"
    )
    add_bullet(doc, "速度由上一时刻速度和当前加速度递推。")
    add_bullet(doc, "位置由上一时刻位置和当前速度递推。")
    add_bullet(doc, "通过限制控制量范围，可以直接控制最大速度、最大加速度和转弯变化。")

    add_heading(doc, "3. 降低模型学习负担", 2)
    add_body(
        doc,
        "未来坐标序列中相邻点高度相关，模型直接学习坐标分布时，需要同时学习位置分布和运动连续性。控制量更接近运动变化本身，例如加速、减速、转弯和保持速度，因此 flow 在控制空间中建模可能更符合动态目标的实际运动规律。"
    )
    add_bullet(doc, "坐标空间关注“未来在哪里”。")
    add_bullet(doc, "控制空间关注“未来如何运动”。")
    add_bullet(doc, "对于动态目标预测，后者更符合运动生成过程。")

    add_heading(doc, "4. 便于引入物理约束而不是后处理", 2)
    add_body(
        doc,
        "如果在坐标输出后再加平滑或约束，容易变成后处理。动力学控制流则是在生成变量层面引入约束，控制量本身就可以被限制和正则化，轨迹合理性成为生成机制的一部分。"
    )
    add_bullet(doc, "可以直接对加速度、速度增量、转向变化进行约束。")
    add_bullet(doc, "可以让所有 K 条采样分支都满足基本动力学限制。")
    add_bullet(doc, "相比只约束 best-of-many 中最接近真值的一条，更能提升多模态预测的整体有效性。")

    add_heading(doc, "五、核心算法流程", 1)
    add_bullet(doc, "输入动态目标历史轨迹，计算当前状态，包括当前位置、速度、加速度和航向。")
    add_bullet(doc, "训练时将真实未来轨迹转换为控制量序列，例如速度增量或加速度序列。")
    add_bullet(doc, "使用 STGlow 的 flow 结构学习控制量序列的条件分布，而不是学习坐标序列分布。")
    add_bullet(doc, "推理时从潜变量采样，经过 flow 反变换得到 K 条未来控制量序列。")
    add_bullet(doc, "将每条控制量序列输入显式运动学积分器，得到 K 条未来轨迹。")
    add_bullet(doc, "用轨迹误差、控制量似然和动力学合理性共同训练模型。")

    add_heading(doc, "六、与原 STGlow 的区别", 1)
    add_bullet(doc, "原 STGlow 的建模对象是未来坐标序列，改进后建模对象是未来控制量序列。")
    add_bullet(doc, "原 STGlow 的轨迹连续性主要靠网络学习，改进后由运动学积分过程显式保证。")
    add_bullet(doc, "原 STGlow 生成多条未来坐标，改进后生成多条未来运动过程，再得到多条轨迹。")
    add_bullet(doc, "原 STGlow 的物理合理性主要依靠损失函数，改进后物理合理性进入生成过程本身。")

    add_heading(doc, "七、实验验证思路", 1)
    add_body(
        doc,
        "实验不能只比较 ADE/FDE，还需要证明动力学控制流确实让轨迹更合理。因此计划从精度、多模态和运动合理性三个方面验证。"
    )
    add_bullet(doc, "精度指标：ADE、FDE、minADE、minFDE。")
    add_bullet(doc, "多模态指标：top-k 命中率、轨迹多样性、有效采样比例。")
    add_bullet(doc, "动力学指标：速度违规率、加速度违规率、平均 jerk、轨迹平滑度。")
    add_bullet(doc, "场景分类指标：直行、转弯、加速、减速、低速/悬停场景分别统计误差。")
    add_bullet(doc, "消融实验：原 STGlow、坐标流加动力学损失、动力学控制流、动力学控制流加控制量约束。")

    add_heading(doc, "八、下一步计划", 1)
    add_bullet(doc, "在现有 STGlow 代码中定位 future encoding、flow 训练目标、decoder 和 infer 过程。")
    add_bullet(doc, "实现未来轨迹到控制量序列的转换函数，优先尝试速度增量或加速度表示。")
    add_bullet(doc, "修改 flow 的训练输入，使其学习控制量序列分布。")
    add_bullet(doc, "实现运动学积分模块，将控制量序列还原为未来轨迹。")
    add_bullet(doc, "设计动力学约束损失，并保证该损失作用于所有采样分支。")
    add_bullet(doc, "进行消融实验，重点比较轨迹平滑度、速度/加速度违规率和 ADE/FDE。")

    add_heading(doc, "九、本周总结", 1)
    add_body(
        doc,
        "本周将轨迹预测算法创新进一步聚焦为“动力学控制流”。该方向不是在 STGlow 前端或后端额外堆模块，而是改变生成流的核心建模空间：由未来坐标序列分布改为未来控制量序列分布。这样既保留了 STGlow 的多模态生成优势，又将动态目标运动连续性和物理合理性融入生成机制，有望提升预测轨迹的精度、平滑性和可用性。"
    )

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = footer.add_run("动力学控制流轨迹预测创新周报")
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(128, 128, 128)
    set_font(r)

    doc.save(OUT_PATH)


if __name__ == "__main__":
    build_doc()
