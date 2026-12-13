
import React, { useEffect, useRef } from 'react';
import * as d3 from 'd3';
import { useModel } from 'umi';
import './index.less';
import data2 from '../../../public/data/miserables.json';

const Scatter2: React.FC = () => {
    const svgRef = useRef<SVGSVGElement>(null);
    const { setS1Data } = useModel('test');

    const margin = { left: 30, right: 10, top: 10, bottom: 20 };

    const drawScatter = (data: any) => {
        const width = svgRef.current?.clientWidth!;
        const height = svgRef.current?.clientHeight!;

        const clipWidth = width - margin.left - margin.right;
        const clipHeight = height - margin.top - margin.bottom;

        // 复制节点和边数据，避免直接修改导入的数据
        const nodes = data.nodes.map((d: any) => ({ ...d }));
        const links = data.links.map((d: any) => ({ ...d }));

        const svg = d3.select(svgRef.current).select('.force');

        // 清空之前的绘图
        svg.selectAll('*').remove();

        // 创建力导向图仿真器
        const simulation = d3.forceSimulation(nodes)
            .force(
                'link',
                d3.forceLink(links)
                    .id((d: any) => d.id)
                    .distance(50)
            )
            .force('charge', d3.forceManyBody().strength(-120))
            .force(
                'center',
                d3.forceCenter(clipWidth / 2, clipHeight / 2)
            );

        // 添加边
        const link = svg.append('g')
            .attr('class', 'links')
            .selectAll('line')
            .data(links)
            .enter()
            .append('line')
            .attr('stroke', '#999')
            .attr('stroke-opacity', 0.6)
            .attr('stroke-width', (d: any) => Math.sqrt(d.value));

        // 添加节点
        const node = svg.append('g')
            .attr('class', 'nodes')
            .selectAll('circle')
            .data(nodes)
            .enter()
            .append('circle')
            .attr('r', 6)
            .attr('fill', (d: any) => d3.schemeCategory10[d.group % 10])
            .attr('stroke', '#fff')
            .attr('stroke-width', 1.5);

        // 仿真器每次更新时重新设置节点和边的位置
        simulation.on('tick', () => {
            link
                .attr('x1', (d: any) => d.source.x)
                .attr('y1', (d: any) => d.source.y)
                .attr('x2', (d: any) => d.target.x)
                .attr('y2', (d: any) => d.target.y);

            node
                .attr('cx', (d: any) => d.x)
                .attr('cy', (d: any) => d.y);
        });

        // 定义矩形选择框
        const brush = d3.brush()
            .extent([
                [0, 0],
                [clipWidth, clipHeight],
            ])
            .on('end', (event: any) => {
                if (!event.selection) {
                    setS1Data([]);
                    node.attr('stroke', '#fff')
                        .attr('stroke-width', 1.5);
                    return;
                }

                const [[x0, y0], [x1, y1]] = event.selection;

                // 获取矩形框选中的节点
                const selectedNodes = nodes.filter((d: any) => {
                    return (
                        d.x >= x0 &&
                        d.x <= x1 &&
                        d.y >= y0 &&
                        d.y <= y1
                    );
                });

                // 高亮被选中的节点
                node
                    .attr('stroke', (d: any) =>
                        selectedNodes.includes(d) ? '#000' : '#fff'
                    )
                    .attr('stroke-width', (d: any) =>
                        selectedNodes.includes(d) ? 3 : 1.5
                    );

                // 将框选结果传递给左侧直方图
                setS1Data(selectedNodes);
            });

        // 为力导向图添加矩形选择框
        svg.append('g')
            .attr('class', 'brush')
            .call(brush);
    };

    useEffect(() => {
        drawScatter(data2);
    }, []);

    return (
        <svg
            ref={svgRef}
            style={{
                width: '50vw',
                height: '100vh',
            }}
        >
            <g
                className="force"
                transform={`translate(${margin.left}, ${margin.top})`}
            ></g>

            <g
                className="main"
                transform={`translate(${margin.left}, ${margin.top})`}
            ></g>
        </svg>
    );
};

export default Scatter2;
